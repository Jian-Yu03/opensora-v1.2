import torch


def randn_tensor(shape, generator=None, device=None, dtype=None):
    """Generate random tensor with specified shape and properties."""
    if generator is not None:
        return torch.randn(shape, generator=generator, device=device, dtype=dtype)
    else:
        return torch.randn(shape, device=device, dtype=dtype)
