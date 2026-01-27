import torch
from tqdm import tqdm

from opensora.registry import SCHEDULERS
from .rectified_flow import RFlowScheduler, timestep_transform


# ------------------------------ helpers ------------------------------

def _t_scalar(t) -> float:
    """Return scalar float from t (supports Python float or Tensor)."""
    if isinstance(t, torch.Tensor):
        return float(t.flatten()[0].item())
    return float(t)


def _match_norm_like(ref: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Scale `src` per-sample to match L2-norm of `ref`. Works for shapes [B, ...]."""
    bsz = ref.shape[0]
    ref_n = ref.reshape(bsz, -1).norm(dim=1, keepdim=True)
    src_n = src.reshape(bsz, -1).norm(dim=1, keepdim=True)
    eps = torch.finfo(torch.float32).eps
    scale = (ref_n / src_n.clamp_min(eps)).view(bsz, *([1] * (ref.dim() - 1)))
    return src * scale


def _ema_update_and_get(ema_raw_prev, new_value, steps_prev: int, decay: float, unbiased: bool):
    if ema_raw_prev is None or steps_prev == 0:
        ema_use = new_value
        if unbiased:
            ema_raw_new = (1.0 - decay) * new_value
        else:
            ema_raw_new = new_value
        steps_new = 1
        return ema_raw_new, steps_new, ema_use

    if unbiased:
        debias = 1 - decay**steps_prev
        eps = float(torch.finfo(torch.float32).eps)
        ema_use = ema_raw_prev / max(debias, eps)
    else:
        ema_use = ema_raw_prev

    ema_raw_new = decay * ema_raw_prev + (1.0 - decay) * new_value
    steps_new = steps_prev + 1
    return ema_raw_new, steps_new, ema_use


def _guidance_value(guidance, t_float: float, start_t: float, end_t: float, off_scale: float) -> float:
    """Compute guidance scale g(t) with an active interval [start_t, end_t]."""
    in_window = start_t <= t_float <= end_t
    if not in_window:
        return float(off_scale)

    g = guidance(t_float) if callable(guidance) else float(guidance)
    return float(g)


@SCHEDULERS.register_module("rflow-ema")
class RFLOW_EMA:
    def __init__(
        self,
        num_sampling_steps=10,
        num_timesteps=1000,
        cfg_scale=4.0,
        use_discrete_timesteps=False,
        use_timestep_transform=False,
        guidance=1.0,
        ema_decay=0.9,
        preserve_v_norm=False,
        gui_start_time=0.0,
        gui_end_time=1.0,
        gui_off_guidance_scale=1.0,
        cfg_start_time=0.0,
        cfg_end_time=1.0,
        cfg_off_guidance_scale=1.0,
        unbiased_ema=False,
        **kwargs,
    ):
        self.num_sampling_steps = num_sampling_steps
        self.num_timesteps = num_timesteps
        self.cfg_scale = cfg_scale
        self.use_discrete_timesteps = use_discrete_timesteps
        self.use_timestep_transform = use_timestep_transform

        self.guidance = guidance
        self.ema_decay = float(ema_decay)
        self.preserve_v_norm = bool(preserve_v_norm)

        self.gui_start_time = float(gui_start_time)
        self.gui_end_time = float(gui_end_time)
        self.gui_off_guidance_scale = float(gui_off_guidance_scale)

        self.cfg_start_time = float(cfg_start_time)
        self.cfg_end_time = float(cfg_end_time)
        self.cfg_off_guidance_scale = float(cfg_off_guidance_scale)

        self.unbiased_ema = bool(unbiased_ema)

        self._ema_raw = None
        self._ema_steps = 0

        self.scheduler = RFlowScheduler(
            num_timesteps=num_timesteps,
            num_sampling_steps=num_sampling_steps,
            use_discrete_timesteps=use_discrete_timesteps,
            use_timestep_transform=use_timestep_transform,
            **kwargs,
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
    ):
        if guidance_scale is None:
            guidance_scale = self.cfg_scale

        self._ema_raw = None
        self._ema_steps = 0

        n = len(prompts)
        model_args = text_encoder.encode(prompts)
        y_null = text_encoder.null(n)
        model_args["y"] = torch.cat([model_args["y"], y_null], 0)
        if additional_args is not None:
            model_args.update(additional_args)

        timesteps = [(1.0 - i / self.num_sampling_steps) * self.num_timesteps for i in range(self.num_sampling_steps)]
        if self.use_discrete_timesteps:
            timesteps = [int(round(t)) for t in timesteps]
        timesteps = [torch.tensor([t] * z.shape[0], device=device) for t in timesteps]
        if self.use_timestep_transform:
            timesteps = [timestep_transform(t, additional_args, num_timesteps=self.num_timesteps) for t in timesteps]

        if mask is not None:
            noise_added = torch.zeros_like(mask, dtype=torch.bool)
            noise_added = noise_added | (mask == 1)

        progress_wrap = tqdm if progress else (lambda x: x)
        for i, t in progress_wrap(enumerate(timesteps)):
            t_val = _t_scalar(t) / float(self.num_timesteps)

            # mask for adding noise
            if mask is not None:
                mask_t = mask * self.num_timesteps
                x0 = z.clone()
                x_noise = self.scheduler.add_noise(x0, torch.randn_like(x0), t)

                mask_t_upper = mask_t >= t.unsqueeze(1)
                model_args["x_mask"] = mask_t_upper.repeat(2, 1)
                mask_add_noise = mask_t_upper & ~noise_added

                z = torch.where(mask_add_noise[:, None, :, None, None], x_noise, x0)
                noise_added = mask_t_upper

            # classifier-free guidance (with optional time gating)
            use_cfg = guidance_scale if (self.cfg_start_time <= t_val <= self.cfg_end_time) else self.cfg_off_guidance_scale
            z_in = torch.cat([z, z], 0)
            t_cat = torch.cat([t, t], 0)
            pred = model(z_in, t_cat, **model_args).chunk(2, dim=1)[0]
            pred_cond, pred_uncond = pred.chunk(2, dim=0)
            v_pred = pred_uncond + use_cfg * (pred_cond - pred_uncond)

            v_pred_fp32 = v_pred.to(torch.float32)
            ema_raw_new, steps_new, ema_use = _ema_update_and_get(
                self._ema_raw, v_pred_fp32, self._ema_steps, self.ema_decay, self.unbiased_ema
            )
            if self.preserve_v_norm:
                ema_use = _match_norm_like(v_pred_fp32, ema_use)

            g = _guidance_value(self.guidance, t_val, self.gui_start_time, self.gui_end_time, self.gui_off_guidance_scale)
            v_blend = g * v_pred_fp32 + (1.0 - g) * ema_use
            v_blend = v_blend.to(v_pred.dtype)

            dt = timesteps[i] - timesteps[i + 1] if i < len(timesteps) - 1 else timesteps[i]
            dt = dt / self.num_timesteps
            z = z + v_blend * dt[:, None, None, None, None]

            if mask is not None:
                z = torch.where(mask_t_upper[:, None, :, None, None], z, x0)

            self._ema_raw = ema_raw_new.detach()
            self._ema_steps = steps_new

        return z

    def training_losses(self, model, x_start, model_kwargs=None, noise=None, mask=None, weights=None, t=None):
        return self.scheduler.training_losses(model, x_start, model_kwargs, noise, mask, weights, t)
