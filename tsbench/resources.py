"""Optional runtime CUDA batch planning for the InceptionTime architecture.

The planner sees shapes only, never validation/test examples. A smaller physical
batch changes BatchNorm statistics and the optimization trajectory: it is a
recorded resource adaptation, not an equivalent logical batch with accumulation.
No probes are run on import. CPU planning performs no forward/backward pass.
"""

from __future__ import annotations

import gc
import math
import time

import torch


class BatchPlanningError(RuntimeError):
    """No supported training batch can fit the selected device budget."""


def _cuda_memory(device):
    free, total = torch.cuda.mem_get_info(device)
    return int(free), int(total)


def _is_oom(exc):
    return isinstance(exc, torch.OutOfMemoryError) or (
        isinstance(exc, RuntimeError)
        and ("out of memory" in str(exc).lower() or "cuda_error_out_of_memory" in str(exc).lower())
    )


def _estimated_training_bytes(batch, channels, length):
    # Deliberately conservative initial bound for six standard 32-filter modules:
    # retained bottleneck, pooling indices/output, BN and residual activations,
    # gradients and convolution workspaces. It only selects a safe first probe;
    # the actual decision then uses measured CUDA peak allocation.
    return int(batch * length * 4 * (4608 + 3 * channels) + 64 * 1024**2)


def _measure_cuda_batch(channels, length, classes, batch, device):
    """Measure two genuine Adam updates on a disposable randomly initialized model.

    First update allocates optimizer state and warms kernels; second update is
    timed. All PyTorch CPU/CUDA RNG state and cuDNN flags are restored. No model,
    input tensor, optimizer state or gradients are retained after the probe.
    """
    from .models.native import InceptionTime

    cuda_index = device.index if device.index is not None else torch.cuda.current_device()
    model = optimizer = x = y = logits = loss = None
    old_benchmark = torch.backends.cudnn.benchmark
    old_deterministic = torch.backends.cudnn.deterministic
    try:
        with torch.random.fork_rng(devices=[cuda_index]):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.cuda.empty_cache()
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            model = InceptionTime(channels, classes).to(device)
            model.train()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            x = torch.randn(batch, channels, length, device=device)
            y = torch.randint(classes, (batch,), device=device)
            seconds = None
            for step in range(2):
                torch.cuda.synchronize(device)
                started = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits, y)
                loss.backward()
                optimizer.step()
                torch.cuda.synchronize(device)
                if step == 1:
                    seconds = time.perf_counter() - started
            peak = max(0, torch.cuda.max_memory_allocated(device) - baseline)
            return {"peak_increment_bytes": int(peak), "step_seconds": seconds}
    finally:
        model = optimizer = x = y = logits = loss = None
        gc.collect()
        torch.backends.cudnn.benchmark = old_benchmark
        torch.backends.cudnn.deterministic = old_deterministic
        torch.cuda.empty_cache()


def plan_batch_size(
    n_channels,
    seq_len,
    n_classes,
    requested_batch,
    device,
    max_samples=None,
    *,
    headroom_fraction=0.20,
):
    """Return ``(physical_batch_size, JSON-serialisable_metadata)``.

    CUDA policy: leave ``headroom_fraction`` of currently available memory free,
    choose a conservative first candidate by shape, then probe descending batches
    until a complete Adam update fits the budget. Requested batch is never raised.
    Batch size 1 is rejected because BatchNorm training needs usable batches.

    This is an optional engineering policy, not a published InceptionTime setting.
    It should be applied once per dataset/device and its returned metadata saved.
    """
    dimensions = (n_channels, seq_len, n_classes, requested_batch)
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in dimensions):
        raise ValueError("channels, length, classes and requested_batch must be positive integers")
    if requested_batch < 2:
        raise ValueError("Training batch size must be at least 2")
    if not 0 < headroom_fraction < 1:
        raise ValueError("headroom_fraction must be between 0 and 1")
    if max_samples is not None and (not isinstance(max_samples, int) or max_samples < 2):
        raise ValueError("At least two training samples are needed")
    device = torch.device(device)
    effective_requested = (
        min(requested_batch, max_samples) if max_samples is not None else requested_batch
    )
    metadata = {
        "policy": "shape_bound_then_cuda_training_probe_v1",
        "requested_batch_size": requested_batch,
        "max_samples": max_samples,
        "device": str(device),
        "headroom_fraction": headroom_fraction,
        "uses_gradient_accumulation": False,
        "batchnorm_note": "Physical batch reduction changes BatchNorm/optimization; not equivalent to the requested batch.",
        "probe_data": "synthetic shape-only data; no archive samples used",
        "attempts": [],
    }
    if device.type == "cpu":
        metadata.update(
            policy="cpu_no_probe",
            physical_batch_size=effective_requested,
            resource_reduction=False,
            sample_count_cap=effective_requested < requested_batch,
        )
        return effective_requested, metadata
    if device.type != "cuda":
        raise ValueError("Automatic batch planning currently supports cpu and cuda devices")
    if not torch.cuda.is_available():
        raise BatchPlanningError("CUDA was selected but is unavailable; select --device cpu")
    free, total = _cuda_memory(device)
    budget = math.floor(free * (1 - headroom_fraction))
    metadata.update(
        free_memory_bytes=free, total_memory_bytes=total, allocation_budget_bytes=budget
    )
    candidate = effective_requested
    while candidate > 2 and _estimated_training_bytes(candidate, n_channels, seq_len) > budget:
        candidate = max(2, candidate // 2)
    metadata["first_probe_batch_size"] = candidate
    while candidate >= 2:
        attempt = {"batch_size": candidate}
        try:
            measured = _measure_cuda_batch(n_channels, seq_len, n_classes, candidate, device)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            attempt.update(status="out_of_memory", error=str(exc))
        else:
            attempt.update(measured)
            if measured["peak_increment_bytes"] <= budget:
                attempt["status"] = "fits_with_headroom"
                metadata["attempts"].append(attempt)
                metadata.update(
                    physical_batch_size=candidate,
                    resource_reduction=candidate < effective_requested,
                    sample_count_cap=effective_requested < requested_batch,
                )
                return candidate, metadata
            attempt["status"] = "insufficient_headroom"
        metadata["attempts"].append(attempt)
        if candidate == 2:
            break
        candidate = max(2, candidate // 2)
    raise BatchPlanningError(
        "InceptionTime cannot fit a physical batch of 2 with the requested memory headroom "
        f"for shape [channels={n_channels}, time={seq_len}] on {device}. "
        "Use a larger GPU or CPU, or explicitly choose a different preprocessing protocol. "
        f"Probe details: {metadata}"
    )
