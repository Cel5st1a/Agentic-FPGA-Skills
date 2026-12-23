"""Validate and flatten original-model outputs in C order."""

import math


def reference_rows(payload, sample_shape=None):
    if isinstance(payload, dict):
        payload = next((payload[key] for key in ("outputs", "inputs", "samples", "data") if key in payload), None)
    if not isinstance(payload, list) or not payload:
        raise ValueError("reference requires a nonempty sample list")
    first = payload[0]
    if sample_shape is None:
        dims = []
        while isinstance(first, list) and first:
            dims.append(len(first))
            first = first[0]
        sample_shape = tuple(dims)
    if not sample_shape or any(type(dim) is not int or dim <= 0 for dim in sample_shape):
        raise ValueError("reference sample dimensions must be positive integers")
    width = math.prod(sample_shape)

    def flatten(value, shape):
        if not shape:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("expected a finite numeric scalar")
            yield float(value)
        else:
            if not isinstance(value, list) or len(value) != shape[0]:
                raise ValueError(f"expected dimension {shape[0]}")
            for part in value:
                yield from flatten(part, shape[1:])

    rows = []
    for index, sample in enumerate(payload):
        shape = sample_shape
        if isinstance(sample, list) and sample and not isinstance(sample[0], list):
            shape = (width,)
        try:
            rows.append(list(flatten(sample, shape)))
        except ValueError as exc:
            raise ValueError(f"reference sample {index}: {exc}") from exc
    return rows


def output_sample_shape(contract):
    shape = (contract.get("model") or {}).get("output_shape")
    if shape is None:
        return None
    samples = (contract.get("verification") or {}).get("samples")
    if (not isinstance(shape, (tuple, list)) or len(shape) < 2 or shape[0] != samples
            or any(type(dim) is not int or dim <= 0 for dim in shape)):
        raise ValueError("model.output_shape must specify the verification sample count and positive dimensions")
    return tuple(shape[1:])
