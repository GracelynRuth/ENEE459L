
from typing import Any, Mapping, Sequence
from quantize import select_calibration, precision_row
from tensors import (
    Tensor,
    TensorError,
    load_model,
    total_parameters,
    materialise_samples,
)

def sweep_precisions(
    model: Mapping[str, Any],
    configs: Sequence[Mapping[str, Any]],
) -> tuple[dict, ...]:

    tensors = list(model["tensors"])
    model_name = model["name"]

    activations = tuple(model.get("activations") or ())
    if not activations:
        raise TensorError("No activation samples found")

    reference = tuple(
        value
        for sample in activations
        for value in sample.data
    )

    rows = []
    seen = set()

    for config in configs:
        label = config.get("label") or config.get("precision") or ""

        if label in seen:
            raise TensorError(
                f"Duplicate configuration label: {label}"
            )

        seen.add(label)

        cfg = dict(config)
        cfg["label"] = label

        policy = config.get("calibration", "all")
        calibration = select_calibration(
            activations,
            policy=policy
        )

        row = precision_row(
            model_name=model_name,
            config=cfg,
            tensors=tensors,
            calibration_values=calibration,
            all_values=reference
        )

        rows.append(row)

    if not rows:
        raise TensorError("No benchmark configurations provided")

    return tuple(rows)