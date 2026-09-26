"""Two fixed training phases; teachers are never used at inference."""
from __future__ import annotations
import copy
import math
import random
import numpy as np
import torch
import models
import task

def portable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, dict):
        return {key: portable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(portable(child) for child in value)
    return value


def require_finite(value) -> None:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise FloatingPointError("nonfinite model or optimizer state")
    elif isinstance(value, dict):
        for child in value.values():
            require_finite(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            require_finite(child)


def restore_training_state(model, optimizer, state: dict, device: torch.device) -> None:
    """Restore all training state, leaving the target's attention window intact."""
    require_finite(state["model"])
    require_finite(state["optimizer"])
    model.load_state_dict(state["model"], strict=True)
    # load_state_dict may share CPU tensors: copy so one child cannot mutate
    # its siblings' parent Adam moments.
    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch_cpu"].cpu())
    if device.type == "cuda":
        if not rng["torch_cuda"]:
            raise ValueError("CUDA continuation needs the saved CUDA RNG")
        torch.cuda.set_rng_state_all([value.cpu() for value in rng["torch_cuda"]])

def alignment_decoder(weight, R, cfg, device):
    """Decode residuals; at R128 impose known query-onehot residual sum zero."""
    w = weight.detach().cpu().double()
    d_in = models.dimension(R, cfg)
    assert tuple(w.shape) == (64, d_in)
    if d_in <= 64:
        decoder = torch.linalg.pinv(w, rcond=1e-8)
        rank = int(torch.linalg.matrix_rank(w))
        assert rank == d_in
        expected = torch.eye(d_in, dtype=torch.float64)
        error = float((decoder @ w - expected).abs().max())
        cast = decoder.to(dtype=torch.float32)
        cast_error = float((cast.double() @ w - expected).abs().max())
        float32_error = float((cast @ w.float() - expected.float()).abs().max())
        condition = float(torch.linalg.cond(w))
    else:
        spans = task.staggered_spans(int(cfg["task"]["arms"]), int(R), cfg)
        c = torch.zeros(d_in, dtype=torch.float64)
        c[slice(*spans["q_arm"])] = 1
        augmented = torch.cat((w, c[None]), dim=0)
        rank = int(torch.linalg.matrix_rank(augmented))
        assert rank == d_in, "constrained decoder rank failure"
        inverse = torch.linalg.inv(augmented)
        decoder = inverse[:, :64]
        projector = torch.eye(d_in, dtype=torch.float64) - torch.outer(c, c) / c.square().sum()
        error = float((decoder @ w @ projector - projector).abs().max())
        full_error = float((inverse @ augmented - torch.eye(d_in, dtype=torch.float64)).abs().max())
        constraint_error = float((c @ decoder).abs().max())
        assert full_error < 1e-10 and constraint_error < 1e-10
        cast = decoder.to(dtype=torch.float32)
        cast_error = float((cast.double() @ w @ projector - projector).abs().max())
        float32_error = float((cast @ w.float() @ projector.float() - projector.float()).abs().max())
        condition = float(torch.linalg.cond(augmented))
    assert math.isfinite(condition) and condition < 1e6, "ill-conditioned alignment decoder"
    assert error < 1e-10
    assert cast_error < 1e-5, "float32 decoder fidelity failure"
    assert float32_error < 1e-5, "float32 arithmetic decoder failure"
    return cast.to(device=device)

def cutoff(job):
    return 3000 if job["family"] == "transformer" else 9000


def prefixes(job):
    return ("emb.", "blocks.0.") if job["family"] == "transformer" else ("inp.", "pre.0.", "blocks.0.")


def partition(job, cfg, model, reward):
    model.zero_grad(set_to_none=True)
    for name, parameter in model.named_parameters():
        router = name.startswith(prefixes(job))
        parameter.requires_grad_(router if not reward else (not router or job["family"] == "transformer"))
    options = dict(cfg[job["family"] + "_training"]["optimizer"])
    options["betas"] = tuple(options["betas"])
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=job["cell"]["lr"], **options)


def paired(tokens, keys, cfg, R=32):
    spans = task.staggered_spans(int(cfg['task']['arms']), R, cfg)
    rho = task.previous_occurrence(keys, R); arrived = rho >= 0
    assert np.all(rho < np.arange(tokens.shape[1])[None, :])
    out = tokens.copy(); source = np.maximum(rho, 0)
    for w, q in (("w_arm", "q_arm"), ("w_key", "q_key"), ("w_context", "q_context")):
        out[:, :, slice(*spans[w])] = np.take_along_axis(tokens[:, :, slice(*spans[q])], source[:, :, None], axis=1) * arrived[:, :, None]
    out[:, :, spans["w_valid"][0]] = arrived
    assert np.array_equal(arrived, tokens[:, :, spans["mask"][0]].astype(bool))
    return out


def hook_features(job, model, values):
    if job["family"] == "transformer":
        return model.blocks[0].register_forward_hook(lambda _, args, out: values.append(out))
    return model.pre[1].register_forward_pre_hook(lambda _, args: values.append(args[0]))


def loss(job, cfg, model, batch, device, step):
    features = []; hook = hook_features(job, model, features)
    try:
        output = model(torch.from_numpy(batch["tokens"]).to(device)).float()
    finally:
        hook.remove()
    assert len(features) == 1
    if step <= cutoff(job):
        target_tokens = torch.from_numpy(paired(batch["tokens"], batch["keys"], cfg, job["cell"]["R"])).to(device)
        with torch.no_grad():
            target = torch.nn.functional.linear(target_tokens, model._teacher_weight, model._teacher_bias)
        residual = features[0].float() - target.float()
        raw = residual.square().mean() / target.float().square().mean().detach().clamp_min(1e-12)
        if job["family"] == "transformer":
            return raw
        coordinates = torch.nn.functional.linear(residual, model._teacher_pinv)
        coordinate = coordinates.square().mean() / target_tokens.float().square().mean().detach().clamp_min(1e-12)
        return .5 * raw + .5 * coordinate
    mask = torch.from_numpy(batch["arrived"]).to(device)
    y = torch.from_numpy(batch["targets"]).to(device).float()
    return torch.nn.functional.binary_cross_entropy_with_logits(output[..., 0][mask], y[mask])


def update(job, cfg, model, optimizer, batch, device, step):
    model.train(); model.zero_grad(set_to_none=True)
    value = loss(job, cfg, model, batch, device, step)
    require_finite(value); value.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            require_finite(parameter.grad)
        else:
            assert parameter.grad is None, name
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["shared_training"]["gradient_clip"])
    require_finite(norm); optimizer.step()
    return float(value.detach())
