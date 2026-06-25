"""Validation for the DatasetBuilder HDF5 v0.3 contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import hdf5plugin  # noqa: F401 - register HDF5 filters before files are opened.
import h5py
import numpy as np


SCHEMA_VERSION = "v0.3"
REQUIRED_ATTRS = (
    "demo_id",
    "success",
    "total_steps",
    "schema_version",
    "nominal_hz",
    "task_name",
    "language_instruction",
    "spatial_chunk_t",
    "lowdim_chunk_t",
    "compression",
    "compression_level",
)

DATASETS: dict[str, tuple[np.dtype[Any], tuple[Any, ...]]] = {
    "/actions/gello_q": (np.dtype("float64"), ("T", 7)),
    "/actions/gello_gripper_cmd": (np.dtype("float64"), ("T",)),
    "/observations/robot_state/q": (np.dtype("float64"), ("T", 7)),
    "/observations/robot_state/dq": (np.dtype("float64"), ("T", 7)),
    "/observations/robot_state/tau_J": (np.dtype("float64"), ("T", 7)),
    "/observations/robot_state/tau_J_d": (np.dtype("float64"), ("T", 7)),
    "/observations/robot_state/O_T_EE": (np.dtype("float64"), ("T", 4, 4)),
    "/observations/robot_state/O_dP_EE": (np.dtype("float64"), ("T", 6)),
    "/observations/gripper/gPO": (np.dtype("uint8"), ("T",)),
    "/observations/gripper/gCU": (np.dtype("uint8"), ("T",)),
    "/observations/ft300s/wrench": (np.dtype("float32"), ("T", 6)),
    "/observations/rgb/top": (np.dtype("uint8"), ("T", 480, 640, 3)),
    "/observations/rgb/side": (np.dtype("uint8"), ("T", 480, 640, 3)),
    "/observations/rgb/wrist": (np.dtype("uint8"), ("T", 2, 480, 640, 3)),
    "/observations/depth/top": (np.dtype("uint16"), ("T", 480, 640)),
    "/observations/depth/side": (np.dtype("uint16"), ("T", 480, 640)),
    "/observations/depth/wrist": (np.dtype("uint16"), ("T", 2, 480, 640)),
    "/observations/tactile_images/bgr": (
        np.dtype("uint8"),
        ("T", 2, 700, 400, 3),
    ),
    "/observations/tactile/force": (
        np.dtype("float32"),
        ("T", 2, 35, 20, 3),
    ),
    "/observations/tactile/force_norm": (
        np.dtype("float32"),
        ("T", 2, 35, 20, 3),
    ),
    "/observations/tactile/force_resultant": (
        np.dtype("float32"),
        ("T", 2, 6),
    ),
}


@dataclass
class ValidationResult:
    attrs: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    nonfinite_counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [json_value(item) for item in value.tolist()]
    return value


def attr_strings(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(json_value(item)) for item in value]


def expected_shape(spec: tuple[Any, ...], total_steps: int) -> tuple[int, ...]:
    return tuple(total_steps if item == "T" else int(item) for item in spec)


def validate_hdf5(h5: h5py.File) -> ValidationResult:
    result = ValidationResult(
        attrs={key: json_value(value) for key, value in h5.attrs.items()}
    )
    for attr in REQUIRED_ATTRS:
        if attr not in h5.attrs:
            result.errors.append(f"missing root attr: {attr}")

    schema_version = result.attrs.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        result.errors.append(
            f"schema_version mismatch: expected {SCHEMA_VERSION}, got {schema_version!r}"
        )

    try:
        total_steps = int(result.attrs.get("total_steps", -1))
    except (TypeError, ValueError):
        total_steps = -1
    if total_steps <= 0:
        result.errors.append(
            f"total_steps must be a positive integer, got {result.attrs.get('total_steps')!r}"
        )

    try:
        nominal_hz = float(result.attrs.get("nominal_hz"))
    except (TypeError, ValueError):
        nominal_hz = float("nan")
    if not np.isfinite(nominal_hz) or nominal_hz <= 0:
        result.errors.append(
            f"nominal_hz must be finite and positive, got {result.attrs.get('nominal_hz')!r}"
        )

    for attr in ("demo_id", "task_name", "language_instruction"):
        value = result.attrs.get(attr)
        if not isinstance(value, str) or not value.strip():
            result.errors.append(f"{attr} root attr must be a non-empty string")

    for path, (dtype, shape_spec) in DATASETS.items():
        if path not in h5:
            result.errors.append(f"missing dataset: {path}")
            continue
        dataset = h5[path]
        if total_steps > 0:
            shape = expected_shape(shape_spec, total_steps)
            if tuple(dataset.shape) != shape:
                result.errors.append(
                    f"{path} shape mismatch: expected {shape}, got {tuple(dataset.shape)}"
                )
        if dataset.dtype != dtype:
            result.errors.append(
                f"{path} dtype mismatch: expected {dtype}, got {dataset.dtype}"
            )

    for path in ("/observations/rgb/wrist", "/observations/depth/wrist"):
        if path in h5 and attr_strings(h5[path].attrs.get("camera_names")) != [
            "wrist1",
            "wrist2",
        ]:
            result.errors.append(f"{path} camera_names attr mismatch")

    for path in (
        "/observations/tactile_images/bgr",
        "/observations/tactile/force",
        "/observations/tactile/force_norm",
        "/observations/tactile/force_resultant",
    ):
        if path in h5 and attr_strings(h5[path].attrs.get("sensor_names")) != [
            "left",
            "right",
        ]:
            result.errors.append(f"{path} sensor_names attr mismatch")

    for path in (
        "/observations/depth/top",
        "/observations/depth/side",
        "/observations/depth/wrist",
    ):
        if path not in h5:
            continue
        if json_value(h5[path].attrs.get("unit")) != "millimeter":
            result.errors.append(f"{path} unit attr mismatch")
        if (
            json_value(h5[path].attrs.get("encoding"))
            != "aligned_depth_to_color_uint16"
        ):
            result.errors.append(f"{path} encoding attr mismatch")

    if "/observations/robot_state/O_T_EE" in h5:
        _validate_transforms(h5["/observations/robot_state/O_T_EE"], result)

    for path in (
        "/actions/gello_q",
        "/actions/gello_gripper_cmd",
        "/observations/robot_state/q",
        "/observations/robot_state/dq",
        "/observations/robot_state/tau_J",
        "/observations/robot_state/tau_J_d",
        "/observations/robot_state/O_dP_EE",
        "/observations/ft300s/wrench",
        "/observations/tactile/force_resultant",
    ):
        if path not in h5:
            continue
        values = np.asarray(h5[path][...])
        count = int(values.size - np.count_nonzero(np.isfinite(values)))
        result.nonfinite_counts[path] = count
        if count:
            result.warnings.append(f"{path} contains {count} non-finite values")

    return result


def _validate_transforms(
    dataset: h5py.Dataset,
    result: ValidationResult,
) -> None:
    if dataset.ndim != 3 or dataset.shape[1:] != (4, 4):
        return
    transforms = np.asarray(dataset[...], dtype=np.float64)
    expected_last_row = np.array([0.0, 0.0, 0.0, 1.0])
    finite_rows = np.all(np.isfinite(transforms), axis=(1, 2))
    if not np.all(finite_rows):
        bad_count = int(np.count_nonzero(~finite_rows))
        result.errors.append(f"O_T_EE contains {bad_count} non-finite transforms")
    last_row_ok = np.all(
        np.isclose(transforms[:, 3, :], expected_last_row, atol=1e-8, rtol=0.0),
        axis=1,
    )
    if not np.all(last_row_ok):
        first = int(np.flatnonzero(~last_row_ok)[0])
        result.errors.append(
            f"O_T_EE last-row validation failed at HDF5 row {first}"
        )

    valid = finite_rows & last_row_ok
    rotations = transforms[valid, :3, :3]
    if not len(rotations):
        return
    identity = np.eye(3)
    orthogonal = np.all(
        np.isclose(
            np.matmul(np.swapaxes(rotations, 1, 2), rotations),
            identity,
            atol=1e-3,
            rtol=1e-3,
        ),
        axis=(1, 2),
    )
    determinants = np.linalg.det(rotations)
    determinant_ok = np.isclose(determinants, 1.0, atol=1e-3, rtol=1e-3)
    invalid_rotation_count = int(np.count_nonzero(~(orthogonal & determinant_ok)))
    if invalid_rotation_count:
        result.warnings.append(
            f"O_T_EE contains {invalid_rotation_count} non-rigid rotation matrices"
        )


def valid_rotation_mask(transforms: np.ndarray) -> np.ndarray:
    transforms = np.asarray(transforms, dtype=np.float64)
    finite = np.all(np.isfinite(transforms), axis=(1, 2))
    expected = np.array([0.0, 0.0, 0.0, 1.0])
    last_row = np.all(
        np.isclose(transforms[:, 3, :], expected, atol=1e-8, rtol=0.0),
        axis=1,
    )
    rotations = transforms[:, :3, :3]
    orthogonal = np.all(
        np.isclose(
            np.matmul(np.swapaxes(rotations, 1, 2), rotations),
            np.eye(3),
            atol=1e-3,
            rtol=1e-3,
        ),
        axis=(1, 2),
    )
    determinant = np.isclose(
        np.linalg.det(rotations), 1.0, atol=1e-3, rtol=1e-3
    )
    return finite & last_row & orthogonal & determinant
