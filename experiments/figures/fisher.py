"""Post-training Fisher measurements for the 25 Heartbeat ensemble members."""

import torch
from torch.func import functional_call, grad, vmap
from torch.nn.functional import cross_entropy

from ..layout import EPSILONS, condition_root
from ..reports import write_csv
from .sharpness import load_member, load_training_data, open_run


def measure(model, inputs, labels):
    """Use the normal-minus-abnormal logit for the exact binary label expectation."""
    model.eval()
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def margin(weights, case):
        logits = functional_call(model, (weights, buffers), case.unsqueeze(0))
        return logits[0, 1] - logits[0, 0]

    jacobian = vmap(grad(margin), in_dims=(None, 0))
    norms = []
    residuals = []
    variances = []
    count = len(labels)
    model.zero_grad(set_to_none=True)
    reconstructed = torch.zeros(sum(p.numel() for p in model.parameters()), dtype=torch.float64)
    for x, y in zip(inputs.split(8), labels.split(8)):
        logits = model(x).double()
        (cross_entropy(logits, y, reduction="sum") / count).backward()
        prob = logits.detach().softmax(dim=1)
        residual = prob[:, 1] - y
        residuals.append(residual)
        variances.append(prob[:, 0] * prob[:, 1])

        # Reduce each block immediately instead of storing an N x P Jacobian.
        block = jacobian(parameters, x)
        rows = torch.cat([g.detach().flatten(1) for g in block.values()], dim=1).double()
        norms.append(rows.square().sum(dim=1))
        reconstructed.add_(residual @ rows)

    squared_norm = torch.cat(norms)
    direct = torch.cat([p.grad.flatten() for p in model.parameters()]).double()
    estimate = reconstructed / count
    error = (direct - estimate).norm() / direct.norm()
    return dict(
        model_trace=(torch.cat(variances) * squared_norm).mean().item(),
        empirical_trace=(torch.cat(residuals).square() * squared_norm).mean().item(),
        mean_gradient_squared=direct.square().sum().item(),
        gradient_relative_error=error.item(),
    )


def main():
    torch.set_num_threads(4)
    rows = []
    for epsilon in (None, *EPSILONS):
        condition = "baseline" if epsilon is None else f"eps{epsilon}"
        folder, record, config = open_run(condition_root("Heartbeat", epsilon))
        classes = config["dataset_identity"]["classes"]
        if config["fic_epsilon"] != epsilon or classes != ["abnormal", "normal"]:
            raise ValueError(f"Unexpected Heartbeat condition: {folder}")
        inputs, labels = load_training_data("Heartbeat", folder, config)
        for seed in range(5):
            path = folder / f"member_{seed}" / "best.pt"
            model, epoch = load_member(path, record, config, "cpu")
            if record["training"][seed]["seed"] != seed or epoch != 1500:
                raise ValueError(f"Unexpected member: {path}")
            row = dict(seed=seed, condition=condition)
            row.update(measure(model, inputs, labels))
            rows.append(row)
            print(condition, seed, row["model_trace"], flush=True)

    rows.sort(key=lambda row: row["seed"])
    write_csv("fisher/heartbeat.csv", rows)


if __name__ == "__main__":
    main()
