"""Shared finite-state checks and gradient accumulation."""
import math
import torch


def require_finite(value):
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise FloatingPointError("Nonfinite tensor")
    elif isinstance(value, dict):
        for child in value.values():
            require_finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            require_finite(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise FloatingPointError("Nonfinite scalar")


def microbatched_update(model, optimizer, batch_size, microbatch, loss_fn, clip):
    """Accumulate episode-weighted mean losses and take one optimizer step.

    ``loss_fn(begin, end)`` computes the mean loss of that episode slice.
    Return the batch loss and the gradient norm before clipping.
    """
    if batch_size < 1 or microbatch < 1:
        raise ValueError("Batch sizes must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for begin in range(0, batch_size, microbatch):
        end = min(begin + microbatch, batch_size)
        loss = loss_fn(begin, end)
        require_finite(loss)
        weight = (end - begin) / batch_size
        (loss * weight).backward()
        total += float(loss.detach().cpu()) * weight
    require_finite([p.grad for p in model.parameters() if p.grad is not None])
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    require_finite(norm)
    optimizer.step()
    require_finite(model.state_dict())
    require_finite(optimizer.state_dict())
    return total, float(norm.detach().cpu())
