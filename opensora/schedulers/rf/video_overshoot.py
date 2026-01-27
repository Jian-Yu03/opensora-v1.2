import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from opensora.registry import SCHEDULERS
from .utils import randn_tensor


class _VideoOvershootCore:
    """
    Video-adapted stochastic rectified-flow overshoot scheduler core.
    Implements the same overshoot mechanism as StochasticRFOvershotDiscreteScheduler
    but adapted for 5D video tensors (B, C, T, H, W).
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        shift: float = 1.0,
        use_timestep_transform: bool = False,
    ):
        # Guard against invalid values
        safe_steps = int(num_train_timesteps) if isinstance(num_train_timesteps, (int, float)) else 1000
        if safe_steps <= 0:
            safe_steps = 1000
        self.num_train_timesteps = safe_steps
        self.shift = shift
        self.use_timestep_transform = use_timestep_transform

        # Build sigma schedule - descending order like the standard implementation
        # timesteps = torch.linspace(
        #     self.num_train_timesteps, 1, self.num_train_timesteps, dtype=torch.float32
        # ).clone()
        timesteps = np.linspace(1, num_train_timesteps, num_train_timesteps, dtype=np.float32)[::-1].copy()
        timesteps = torch.from_numpy(timesteps).to(dtype=torch.float32)
        sigmas = timesteps / self.num_train_timesteps
        # Apply shift (rectified schedule)
        sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)

        # self._all_timesteps = (sigmas * num_train_timesteps).float()
        # self._all_sigmas = sigmas.float()

        self.timesteps = sigmas * num_train_timesteps
        self.sigmas = sigmas.to("cpu")
        self.sigma_min = self.sigmas[-1].item()
        self.sigma_max = self.sigmas[0].item()
        self._step_index = None
        self._begin_index = None

        # Overshoot config - matching the standard implementation
        self.c = 1.0  # Default overshoot coefficient
        self.overshot_func = lambda t_next, step_size_overshoot: t_next + step_size_overshoot
        self.attn_map = None

    @property
    def step_index(self):
        """
        The index counter for current timestep. It will increase 1 after each scheduler step.
        """
        return self._step_index

    @property
    def begin_index(self):
        """
        The index for the first timestep. It should be set from pipeline with `set_begin_index` method.
        """
        return self._begin_index

    def set_begin_index(self, begin_index: int = 0):
        """
        Sets the begin index for the scheduler. This function should be run from pipeline before the inference.

        Args:
            begin_index (`int`):
                The begin index for the scheduler.
        """
        self._begin_index = begin_index

    def set_c(self, c: float):
        """Set the overshoot coefficient."""
        self.c = float(c)

    def set_overshot_func(self, overshot_func):
        """Set the overshoot function."""
        self.overshot_func = overshot_func

    def set_attn_map(self, attn_map):
        """Set attention map for spatial-adaptive overshooting."""
        self.attn_map = attn_map

    def _sigma_to_t(self, sigma):
        return sigma * self.num_train_timesteps

    def set_timesteps(
        self,
        num_inference_steps: int = None,
        device=None,
        sigmas=None,
        mu=None,
    ):
        """
        Sets the discrete timesteps used for the diffusion chain (to be run before inference).
        """
        if sigmas is None:
            self.num_inference_steps = num_inference_steps
            timesteps = np.linspace(
                self._sigma_to_t(self.sigma_max), self._sigma_to_t(self.sigma_min), num_inference_steps
            )
            sigmas = timesteps / self.num_train_timesteps

        # Apply shift transformation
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

        # The sigma index that is taken for the **very** first `step`
        # is always the second index (or the last index if there is only 1)
        # This way we can ensure we don't accidentally skip a sigma in
        # case we start in the middle of the denoising schedule (e.g. for image-to-image)
        pos = 1 if len(indices) > 1 else 0

        return indices[pos].item()

    def _init_step_index(self, timestep):
        """Initialize step index."""
        if self.begin_index is None:
            if isinstance(timestep, torch.Tensor):
                timestep = timestep.to(self.timesteps.device)
            self._step_index = self.index_for_timestep(timestep)
        else:
            self._step_index = self._begin_index

    def step(self, model_output: torch.FloatTensor, timestep: torch.FloatTensor, sample: torch.FloatTensor, generator=None):
        """
        Perform one step of the stochastic overshoot process.

        Args:
            model_output: Model prediction (velocity field)
            sample: Current sample (B, C, T, H, W)
            generator: Random number generator

        Returns:
            Previous sample after overshoot and stochastic correction
        """
        if self._step_index is None:
            self._init_step_index(timestep)

        # Upcast to float32 for numerical stability
        sample = sample.to(torch.float32)

        sigma = self.sigmas[self._step_index]
        sigma_next = self.sigmas[self._step_index + 1]

        # Convert to normalized time t in [0,1] for RF
        t = 1 - sigma
        step_size = sigma - sigma_next

        # Next time step
        t_next = min(t + step_size, 1)

        # Overshoot mechanism - following the standard implementation logic
        if self.attn_map is not None:
            # Spatial-adaptive overshoot
            step_size_overshoot = step_size * self.c * self.attn_map.float()
            t_overshoot = torch.clamp(self.overshot_func(t_next, step_size_overshoot), max=1.0)

            # Handle 5D video tensor (B, C, T, H, W)
            B, C, T, H, W = sample.shape
            # Reshape attention map to match spatial dimensions
            if self.attn_map.dim() == 2:  # Assuming attn_map is (H//2, W//2) or similar
                # Upsample attention map to match video spatial dimensions
                attn_h, attn_w = self.attn_map.shape
                t_overshoot = t_overshoot.reshape(1, 1, 1, attn_h, attn_w)
                t_overshoot = F.interpolate(t_overshoot, size=(H, W), mode="bilinear", align_corners=False)
                t_overshoot = t_overshoot.expand(B, 1, T, H, W)
            elif self.attn_map.dim() == 3:  # Spatio-temporal attention (T, H, W)
                att_t, attn_h, attn_w = self.attn_map.shape
                t_overshoot = t_overshoot.reshape(1, 1, att_t, attn_h, attn_w)
                # Interpolate spatially first, then temporally if needed
                if attn_h != H or attn_w != W:
                    t_overshoot = F.interpolate(
                        t_overshoot.flatten(0, 2).unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
                    )
                    t_overshoot = t_overshoot.squeeze(1).reshape(1, 1, att_t, H, W)
                if att_t != T:
                    t_overshoot = F.interpolate(
                        t_overshoot.squeeze(1), size=(T, H, W), mode="trilinear", align_corners=False
                    )
                    t_overshoot = t_overshoot.unsqueeze(1)
                t_overshoot = t_overshoot.expand(B, 1, T, H, W)

            # ODE advances to t_overshoot
            sample_overshoot = sample + (t_overshoot - t) * (model_output)

            # Calculate coefficients for stochastic correction
            a = t_next / t_overshoot
            b = ((1 - t_next) ** 2 - (a - t_next) ** 2) ** (0.5)
            a = a.expand_as(sample)
            b = b.expand_as(sample)

        else:
            # Global overshoot
            step_size_overshoot = step_size * self.c
            t_overshoot = min(self.overshot_func(t_next, step_size_overshoot), 1.0)
            sample_overshoot = sample + (t_overshoot - t) * (model_output)
            a = t_next / t_overshoot
            b = ((1 - t_next) ** 2 - (a - t_next) ** 2) ** (0.5)
            a = a.expand_as(sample)
            b = b.expand_as(sample)
            # debug print removed

        noise_scale = b

        # Generate random noise matching video tensor shape
        rand_noise = randn_tensor(
            sample.shape,  # (B, C, T, H, W)
            generator=generator,
            device=sample.device,
            dtype=sample.dtype,
        )

        # Stochastic correction: mix overshoot result with reduced noise
        prev_sample = sample_overshoot * a + rand_noise * noise_scale

        # Cast back to model compatible dtype
        prev_sample = prev_sample.to(model_output.dtype)
        self._step_index += 1

        return prev_sample

    def add_noise(self, original_samples: torch.FloatTensor, noise: torch.FloatTensor, timesteps: torch.FloatTensor):
        """Add noise for forward process (compatible with RF)."""
        timepoints = timesteps.float() / self.num_train_timesteps
        timepoints = 1 - timepoints

        # Expand timepoints to match video tensor dimensions
        while timepoints.ndim < original_samples.ndim:
            timepoints = timepoints.unsqueeze(-1)

        return timepoints * original_samples + (1 - timepoints) * noise


@SCHEDULERS.register_module("rflow-video-overshoot")
class RFLOW_VIDEO_OVERSHOOT:
    """
    Video-adapted stochastic rectified flow overshoot scheduler.
    Implements the same overshoot mechanism as the standard StochasticRFOvershotDiscreteScheduler
    but optimized for video generation with 5D tensors.
    """

    def __init__(
        self,
        num_sampling_steps=30,
        num_timesteps=1000,
        cfg_scale=7.0,
        use_discrete_timesteps=False,
        use_timestep_transform=False,
        overshoot_c: float = 1.0,  # Much smaller default for stability
        overshoot_func=None,
        **kwargs,
    ):
        self.num_sampling_steps = num_sampling_steps
        self.num_timesteps = num_timesteps
        self.cfg_scale = cfg_scale
        self.use_discrete_timesteps = use_discrete_timesteps
        self.use_timestep_transform = use_timestep_transform
        self.overshoot_c = float(overshoot_c)

        self.scheduler = _VideoOvershootCore(
            num_train_timesteps=num_timesteps,
            shift=1.0,
            use_timestep_transform=use_timestep_transform,
        )
        self.scheduler.set_c(overshoot_c)

        if overshoot_func is not None:
            self.scheduler.set_overshot_func(overshoot_func)

    def set_attn_map(self, attn_map):
        """Set attention map for spatial-adaptive overshooting."""
        self.scheduler.set_attn_map(attn_map)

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
            # Mask for adding noise
            if mask is not None:
                mask_t = mask * self.num_timesteps
                x0 = z.clone()
                x_noise = self.scheduler.add_noise(x0, torch.randn_like(x0), t)

                mask_t_upper = mask_t >= t.unsqueeze(1)
                model_args["x_mask"] = mask_t_upper.repeat(2, 1)
                mask_add_noise = mask_t_upper & ~noise_added

                z = torch.where(mask_add_noise[:, None, :, None, None], x_noise, x0)
                noise_added = mask_t_upper

            # Classifier-free guidance
            z_in = torch.cat([z, z], 0)
            t_cat = torch.cat([t, t], 0)
            pred = model(z_in, t_cat, **model_args).chunk(2, dim=1)[0]
            pred_cond, pred_uncond = pred.chunk(2, dim=0)
            v_pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

            # Apply stochastic overshoot step
            z = self.scheduler.step(v_pred, t, z, generator=generator)

            if mask is not None:
                mask_t_upper = mask_t >= timesteps[i + 1].unsqueeze(1) if i < len(timesteps) - 1 else mask_t >= 0
                z = torch.where(mask_t_upper[:, None, :, None, None], z, x0)

        return z

    def training_losses(self, model, x_start, model_kwargs=None, noise=None, mask=None, weights=None, t=None):
        """Training losses compatible with RF training."""
        return self.scheduler.training_losses(model, x_start, model_kwargs, noise, mask, weights, t)
