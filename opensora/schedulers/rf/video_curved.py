import numpy as np
import torch
from tqdm import tqdm

from opensora.registry import SCHEDULERS
from .rectified_flow import RFlowScheduler
from .utils import randn_tensor


class _InterpResult:
    def __init__(self):
        self.x_0 = None
        self.x_1 = None
        self.x_t = None
        self.dot_x_t = None


class _AffineInterpSolver:
    """
    Minimal affine interpolation solver matching rectified-flow form:
    X_t = alpha(t) * X_1 + beta(t) * X_0, with alpha(t)=t, beta(t)=1-t.
    """

    def __init__(self):
        self.alpha = lambda t: t
        self.beta = lambda t: 1 - t

    def solve(self, t, x_t=None, dot_x_t=None, x_0=None, x_1=None):
        result = _InterpResult()

        if not isinstance(t, torch.Tensor):
            t = torch.tensor(t, dtype=torch.float32)

        alpha_t = self.alpha(t)
        beta_t = self.beta(t)

        if x_t is not None and dot_x_t is not None:
            result.x_0 = x_t - alpha_t * dot_x_t
            result.x_1 = x_t + beta_t * dot_x_t
        elif x_0 is not None and x_1 is not None:
            result.x_t = alpha_t * x_1 + beta_t * x_0
            result.dot_x_t = x_1 - x_0
        elif x_t is not None and x_0 is not None:
            if torch.is_floating_point(alpha_t) and float(alpha_t) == 0.0:
                result.x_1 = x_0 if dot_x_t is None else x_0 + dot_x_t
            else:
                result.x_1 = (x_t - beta_t * x_0) / alpha_t
            result.dot_x_t = result.x_1 - x_0
        elif x_t is not None and x_1 is not None:
            if torch.is_floating_point(beta_t) and float(beta_t) == 0.0:
                result.x_0 = x_1 if dot_x_t is None else x_1 - dot_x_t
            else:
                result.x_0 = (x_t - alpha_t * x_1) / beta_t
            result.dot_x_t = x_1 - result.x_0
        else:
            raise ValueError("Need at least two variables to solve the interpolation system")

        if x_t is not None:
            result.x_t = x_t
        if dot_x_t is not None:
            result.dot_x_t = dot_x_t
        if x_0 is not None:
            result.x_0 = x_0
        if x_1 is not None:
            result.x_1 = x_1

        return result


class _VideoCurvedCore:
    """
    Video-adapted Stochastic Curved Euler scheduler core.
    Port of image curved scheduler to 5D tensors (B, C, T, H, W).
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        use_timestep_transform: bool = False,
        noise_replacement_rate: "float|str|callable" = 0.5,
    ):
        safe_steps = int(num_train_timesteps) if isinstance(num_train_timesteps, (int, float)) else 1000
        if safe_steps <= 0:
            safe_steps = 1000
        self.num_train_timesteps = safe_steps
        self.shift = shift
        self.use_timestep_transform = use_timestep_transform

        # Build base sigma schedule (descending)
        timesteps = np.linspace(1, num_train_timesteps, num_train_timesteps, dtype=np.float32)[::-1].copy()
        timesteps = torch.from_numpy(timesteps).to(dtype=torch.float32)
        sigmas = timesteps / self.num_train_timesteps
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)

        self.timesteps = sigmas * num_train_timesteps
        self.sigmas = sigmas.to("cpu")
        self.sigma_min = self.sigmas[-1].item()
        self.sigma_max = self.sigmas[0].item()
        self._step_index = None
        self._begin_index = None

        # Interpolation solver
        self.interp_solver = _AffineInterpSolver()

        # Noise replacement rate setup
        if isinstance(noise_replacement_rate, str):
            assert noise_replacement_rate.lower() == "ddpm", "currently only support ddpm"
            self.noise_replacement_rate = self._ddpm_noise_replacement_rate
        elif callable(noise_replacement_rate):
            self.noise_replacement_rate = noise_replacement_rate
        elif isinstance(noise_replacement_rate, (int, float)):
            constant_rate = float(noise_replacement_rate)
            self.noise_replacement_rate = lambda t, t_next: constant_rate
        else:
            raise ValueError(f"Invalid noise_replacement_rate type: {type(noise_replacement_rate)}")

    def _ddpm_noise_replacement_rate(self, t: torch.Tensor, t_next: torch.Tensor) -> torch.Tensor:
        alpha_t = self.interp_solver.alpha(t)
        alpha_t_next = self.interp_solver.alpha(t_next)
        beta_t = self.interp_solver.beta(t)
        beta_t_next = self.interp_solver.beta(t_next)
        return 1 - (alpha_t * beta_t_next) / (alpha_t_next * beta_t + 1e-8)

    @property
    def step_index(self):
        return self._step_index

    @property
    def begin_index(self):
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0):
        self._begin_index = begin_index

    def _sigma_to_t(self, sigma):
        return sigma * self.num_train_timesteps

    def set_timesteps(
        self,
        num_inference_steps: int = None,
        device=None,
        sigmas=None,
        mu=None,
    ):
        if sigmas is None:
            self.num_inference_steps = num_inference_steps
            timesteps = np.linspace(
                self._sigma_to_t(self.sigma_max), self._sigma_to_t(self.sigma_min), num_inference_steps
            )
            sigmas = timesteps / self.num_train_timesteps

        sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)

        sigmas = torch.from_numpy(sigmas).to(dtype=torch.float32, device=device)
        timesteps = sigmas * self.num_train_timesteps

        self.timesteps = timesteps.to(device=device)
        self.sigmas = torch.cat([sigmas, torch.zeros(1, device=sigmas.device)])

        self._step_index = None
        self._begin_index = None

    def index_for_timestep(self, timestep, schedule_timesteps=None):
        if schedule_timesteps is None:
            schedule_timesteps = self.timesteps
        indices = (schedule_timesteps == timestep).nonzero()
        pos = 1 if len(indices) > 1 else 0
        return indices[pos].item()

    def _init_step_index(self, timestep):
        if self.begin_index is None:
            if isinstance(timestep, torch.Tensor):
                timestep = timestep.to(self.timesteps.device)
            self._step_index = self.index_for_timestep(timestep)
        else:
            self._step_index = self._begin_index

    def step(self, model_output: torch.FloatTensor, timestep: torch.FloatTensor, sample: torch.FloatTensor, generator=None):
        if self._step_index is None:
            self._init_step_index(timestep)

        sample = sample.to(torch.float32)

        sigma = self.sigmas[self._step_index]
        sigma_next = self.sigmas[self._step_index + 1]

        t = 1 - sigma
        t_next = 1 - sigma_next

        x_t = sample
        v_t = model_output

        dtype = v_t.dtype
        x_t = x_t.to(torch.float32)
        v_t = v_t.to(torch.float32)

        interp = self.interp_solver.solve(t, x_t=x_t, dot_x_t=v_t)
        x_1_pred = interp.x_1
        x_0_pred = interp.x_0

        noise = randn_tensor(x_t.shape, generator=generator, device=x_t.device, dtype=torch.float32)

        noise_replacement_factor = self.noise_replacement_rate(t, t_next)
        if isinstance(noise_replacement_factor, torch.Tensor):
            noise_replacement_factor = noise_replacement_factor.to(x_t.device)
        else:
            noise_replacement_factor = torch.tensor(noise_replacement_factor, device=x_t.device, dtype=torch.float32)

        x_0_pred_refreshed = (
            (1 - noise_replacement_factor) * x_0_pred + torch.sqrt(1 - (1 - noise_replacement_factor) ** 2) * noise
        )

        next_interp = self.interp_solver.solve(t_next, x_0=x_0_pred_refreshed, x_1=x_1_pred)
        prev_sample = next_interp.x_t
        prev_sample = prev_sample.to(dtype)

        self._step_index += 1
        return prev_sample

    def add_noise(self, original_samples: torch.FloatTensor, noise: torch.FloatTensor, timesteps: torch.FloatTensor):
        timesteps = timesteps.to(original_samples.device)
        if timesteps.max() > 1.0:
            timesteps = timesteps / self.num_train_timesteps
        while len(timesteps.shape) < len(original_samples.shape):
            timesteps = timesteps.unsqueeze(-1)
        alpha_t = timesteps
        beta_t = 1 - timesteps
        return alpha_t * original_samples + beta_t * noise


@SCHEDULERS.register_module("rflow-video-curved")
class RFLOW_VIDEO_CURVED:
    """
    Video-adapted Stochastic Curved Euler scheduler wrapper for sampling.
    """

    def __init__(
        self,
        num_sampling_steps=30,
        num_timesteps=1000,
        cfg_scale=7.0,
        use_discrete_timesteps=False,
        use_timestep_transform=False,
        shift: float = 1.0,
        noise_replacement_rate: "float|str|callable" = "ddpm",
        **kwargs,
    ):
        self.num_sampling_steps = num_sampling_steps
        self.num_timesteps = num_timesteps
        self.cfg_scale = cfg_scale
        self.use_discrete_timesteps = use_discrete_timesteps
        self.use_timestep_transform = use_timestep_transform

        self.scheduler = _VideoCurvedCore(
            num_train_timesteps=num_timesteps,
            shift=shift,
            use_timestep_transform=use_timestep_transform,
            noise_replacement_rate=noise_replacement_rate,
        )

    def sample(
        self,
        model,
        text_encoder,
        z,
        prompts,
        device,
        additional_args=None,
        mask=None,
        guidance_scale=None,
        progress=True,
        generator=None,
    ):
        if guidance_scale is None:
            guidance_scale = self.cfg_scale

        n = len(prompts)
        model_args = text_encoder.encode(prompts)
        y_null = text_encoder.null(n)
        model_args["y"] = torch.cat([model_args["y"], y_null], 0)
        if additional_args is not None:
            model_args.update(additional_args)

        self.scheduler.set_timesteps(self.num_sampling_steps, device)
        timesteps = self.scheduler.timesteps
        timesteps = [torch.full((z.shape[0],), t, device=device, dtype=torch.float32) for t in timesteps]

        if mask is not None:
            noise_added = torch.zeros_like(mask, dtype=torch.bool)
            noise_added = noise_added | (mask == 1)

        progress_wrap = tqdm if progress else (lambda x: x)
        for i, t in progress_wrap(enumerate(timesteps)):
            if mask is not None:
                mask_t = mask * self.num_timesteps
                x0 = z.clone()
                x_noise = self.scheduler.add_noise(x0, torch.randn_like(x0), t)

                mask_t_upper = mask_t >= t.unsqueeze(1)
                model_args["x_mask"] = mask_t_upper.repeat(2, 1)
                mask_add_noise = mask_t_upper & ~noise_added

                z = torch.where(mask_add_noise[:, None, :, None, None], x_noise, x0)
                noise_added = mask_t_upper

            z_in = torch.cat([z, z], 0)
            t_cat = torch.cat([t, t], 0)
            pred = model(z_in, t_cat, **model_args).chunk(2, dim=1)[0]
            pred_cond, pred_uncond = pred.chunk(2, dim=0)
            v_pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

            z = self.scheduler.step(v_pred, t, z, generator=generator)

            if mask is not None:
                mask_t_upper = mask_t >= timesteps[i + 1].unsqueeze(1) if i < len(timesteps) - 1 else mask_t >= 0
                z = torch.where(mask_t_upper[:, None, :, None, None], z, x0)

        return z

    def training_losses(self, model, x_start, model_kwargs=None, noise=None, mask=None, weights=None, t=None):
        # Reuse RF training losses to keep consistency
        rflow = RFlowScheduler(
            num_timesteps=self.num_timesteps,
            num_sampling_steps=self.num_sampling_steps,
            use_discrete_timesteps=self.use_discrete_timesteps,
            use_timestep_transform=self.use_timestep_transform,
        )
        return rflow.training_losses(model, x_start, model_kwargs, noise, mask, weights, t)
