"""Render one HDF5 demo into one static report directory."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_name] = "1"

import hdf5plugin  # noqa: F401 - register filters before h5py opens a file.
import h5py
from jinja2 import Environment, FileSystemLoader, select_autoescape
import numpy as np

from .plots import (
    contact_sheet,
    depth_limits,
    depth_transform,
    paired_contact_sheet,
    plot_components,
    plot_ee_trajectory,
    plot_force_resultant,
    plot_gripper,
    plot_joint_comparison,
    plot_paired_tactile_quiver,
    plot_wrench,
    read_sampled,
    tactile_scales,
    uniform_sample_indices,
)
from .publication import (
    assets_complete,
    create_staging_dir,
    publish_directory,
    signature,
    write_json_atomic,
)
from .schema import SCHEMA_VERSION, ValidationResult, json_value, validate_hdf5


RENDERER_VERSION = "1.2.0"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_ROOT = PACKAGE_ROOT / "templates"
STATIC_ROOT = PACKAGE_ROOT / "static"

LOWDIM_ASSETS = (
    "assets/joint_q.svg",
    "assets/joint_dq.svg",
    "assets/joint_torque.svg",
    "assets/ft300s_wrench.svg",
    "assets/gripper.svg",
    "assets/force_resultant.svg",
    "assets/ee_velocity.svg",
)
SPATIAL_ASSETS = (
    "assets/rgb_top.webp",
    "assets/rgb_side.webp",
    "assets/rgb_wrist1.webp",
    "assets/rgb_wrist2.webp",
    "assets/depth_top.webp",
    "assets/depth_side.webp",
    "assets/depth_wrist1.webp",
    "assets/depth_wrist2.webp",
    "assets/tactile_rgb_pair.webp",
    "assets/tactile_force_pair.png",
    "assets/ee_trajectory.png",
)
SUCCESS_ASSETS = ["assets/report.css", *LOWDIM_ASSETS, *SPATIAL_ASSETS]
FAILURE_ASSETS = ["assets/report.css"]


def _jinja() -> Environment:
    return Environment(
        loader=FileSystemLoader(TEMPLATE_ROOT),
        autoescape=select_autoescape(("html", "xml")),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def _source_record(source: Path) -> dict[str, Any]:
    stat = source.stat()
    return {
        "path": source.as_posix(),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _read_existing_manifest(output_dir: Path) -> dict[str, Any] | None:
    path = output_dir / "manifest.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def _rendering_parameters(sample_count: int) -> dict[str, Any]:
    return {
        "sample_count": int(sample_count),
        "sample_method": "rounded_uniform_linspace",
        "rgb_format": "webp",
        "depth_format": "webp",
        "tactile_force_format": "png",
        "tactile_pair_layout": "left_right_per_sample",
        "tactile_rgb_source_order": "bgr",
        "tactile_rgb_output_order": "rgb",
        "gripper_command_mapping": "(1-command)*255",
        "timeseries_format": "svg",
        "trajectory_format": "png",
        "depth_percentiles": [1.0, 99.0],
        "trajectory_marker_limit": 200,
        "trajectory_arrow_limit": 40,
        "trajectory_frame_limit": 8,
    }


def _result(
    status: str,
    source: Path,
    output_dir: Path,
    demo_id: str,
    error: str | None = None,
) -> dict[str, Any]:
    payload = {
        "status": status,
        "input_path": source.as_posix(),
        "output_dir": output_dir.as_posix(),
        "report_path": (output_dir / "index.html").as_posix(),
        "manifest_path": (output_dir / "manifest.json").as_posix(),
        "demo_id": demo_id,
    }
    if error:
        payload["error"] = error
    return payload


def _write_result(path: Path | None, payload: dict[str, Any]) -> None:
    if path is not None:
        write_json_atomic(path, payload)


def render_demo(
    input_path: Path,
    output_dir: Path,
    *,
    sample_count: int = 25,
    force: bool = False,
    result_json: Path | None = None,
) -> dict[str, Any]:
    source = input_path.resolve()
    final_dir = output_dir.resolve()
    result_path = result_json.resolve() if result_json else None
    fallback_demo_id = source.stem
    if sample_count <= 0:
        payload = _result(
            "failed",
            source,
            final_dir,
            fallback_demo_id,
            "--sample-count must be positive",
        )
        _write_result(result_path, payload)
        return payload

    source_record: dict[str, Any]
    attrs: dict[str, Any] = {}
    try:
        source_record = _source_record(source)
    except Exception as exc:
        source_record = {"path": source.as_posix()}
        return _publish_failure(
            source,
            final_dir,
            source_record,
            attrs,
            [str(exc)],
            [],
            sample_count,
            fallback_demo_id,
            result_path,
        )

    try:
        with h5py.File(source, "r") as h5:
            attrs = {key: json_value(value) for key, value in h5.attrs.items()}
            demo_id = str(attrs.get("demo_id") or fallback_demo_id)
            parameters = _rendering_parameters(sample_count)
            signature_inputs = {
                "source": source_record,
                "schema_version": attrs.get("schema_version"),
                "renderer_version": RENDERER_VERSION,
                "rendering_parameters": parameters,
            }
            report_signature = signature(signature_inputs)
            existing = _read_existing_manifest(final_dir)
            if (
                not force
                and existing
                and existing.get("status") == "success"
                and existing.get("signature") == report_signature
                and assets_complete(final_dir, list(existing.get("assets") or []))
                and (final_dir / "index.html").is_file()
            ):
                payload = _result("unchanged", source, final_dir, demo_id)
                _write_result(result_path, payload)
                return payload

            validation = validate_hdf5(h5)
            if not validation.ok:
                return _publish_failure(
                    source,
                    final_dir,
                    source_record,
                    validation.attrs,
                    validation.errors,
                    validation.warnings,
                    sample_count,
                    demo_id,
                    result_path,
                    signature_inputs=signature_inputs,
                    report_signature=report_signature,
                    nonfinite_counts=validation.nonfinite_counts,
                )
            return _render_success(
                h5,
                source,
                final_dir,
                source_record,
                validation,
                parameters,
                signature_inputs,
                report_signature,
                sample_count,
                demo_id,
                result_path,
            )
    except Exception as exc:
        return _publish_failure(
            source,
            final_dir,
            source_record,
            attrs,
            [f"{type(exc).__name__}: {exc}"],
            [],
            sample_count,
            str(attrs.get("demo_id") or fallback_demo_id),
            result_path,
        )


def _render_success(
    h5: h5py.File,
    source: Path,
    final_dir: Path,
    source_record: dict[str, Any],
    validation: ValidationResult,
    parameters: dict[str, Any],
    signature_inputs: dict[str, Any],
    report_signature: str,
    sample_count: int,
    demo_id: str,
    result_path: Path | None,
) -> dict[str, Any]:
    staging = create_staging_dir(final_dir)
    try:
        assets_dir = staging / "assets"
        assets_dir.mkdir()
        shutil.copyfile(STATIC_ROOT / "report.css", assets_dir / "report.css")

        total_steps = int(validation.attrs["total_steps"])
        nominal_hz = float(validation.attrs["nominal_hz"])
        time_s = np.arange(total_steps, dtype=np.float64) / nominal_hz
        sample_indices = uniform_sample_indices(total_steps, sample_count)
        warnings = list(validation.warnings)
        if len(np.unique(sample_indices)) < len(sample_indices):
            warnings.append(
                "sample indices contain duplicates because total_steps is smaller "
                "than the requested sample count"
            )

        _render_lowdim(h5, time_s, assets_dir)
        spatial_metadata = _render_spatial(
            h5,
            sample_indices,
            nominal_hz,
            assets_dir,
            warnings,
        )

        manifest = {
            "status": "success",
            "demo_id": demo_id,
            "source": source_record,
            "attrs": validation.attrs,
            "renderer_version": RENDERER_VERSION,
            "schema_version": SCHEMA_VERSION,
            "rendering_parameters": parameters,
            "sample_indices": sample_indices.tolist(),
            "signature_inputs": signature_inputs,
            "signature": report_signature,
            "warnings": warnings,
            "errors": [],
            "nonfinite_counts": validation.nonfinite_counts,
            "spatial_scales": spatial_metadata,
            "assets": SUCCESS_ASSETS,
        }
        _write_demo_files(staging, manifest)
        publish_directory(staging, final_dir)
        payload = _result("success", source, final_dir, demo_id)
        _write_result(result_path, payload)
        return payload
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _render_lowdim(
    h5: h5py.File,
    time_s: np.ndarray,
    assets_dir: Path,
) -> None:
    plot_joint_comparison(
        time_s,
        np.asarray(h5["/observations/robot_state/q"][...]),
        np.asarray(h5["/actions/gello_q"][...]),
        "Franka q",
        "GELLO gello_q",
        "Franka q vs GELLO gello_q",
        assets_dir / "joint_q.svg",
    )
    plot_components(
        time_s,
        np.asarray(h5["/observations/robot_state/dq"][...]),
        [f"J{index}" for index in range(7)],
        "Franka dq",
        assets_dir / "joint_dq.svg",
    )
    plot_joint_comparison(
        time_s,
        np.asarray(h5["/observations/robot_state/tau_J"][...]),
        np.asarray(h5["/observations/robot_state/tau_J_d"][...]),
        "tau_J",
        "tau_J_d",
        "Franka measured vs desired joint torque",
        assets_dir / "joint_torque.svg",
    )
    plot_wrench(
        time_s,
        np.asarray(h5["/observations/ft300s/wrench"][...]),
        assets_dir / "ft300s_wrench.svg",
    )
    plot_gripper(
        time_s,
        np.asarray(h5["/actions/gello_gripper_cmd"][...]),
        np.asarray(h5["/observations/gripper/gPO"][...]),
        np.asarray(h5["/observations/gripper/gCU"][...]),
        assets_dir / "gripper.svg",
    )
    plot_force_resultant(
        time_s,
        np.asarray(h5["/observations/tactile/force_resultant"][...]),
        assets_dir / "force_resultant.svg",
    )
    plot_components(
        time_s,
        np.asarray(h5["/observations/robot_state/O_dP_EE"][...]),
        ("vx", "vy", "vz", "wx", "wy", "wz"),
        "End-effector linear and angular velocity",
        assets_dir / "ee_velocity.svg",
    )


def _render_spatial(
    h5: h5py.File,
    indices: np.ndarray,
    nominal_hz: float,
    assets_dir: Path,
    warnings: list[str],
) -> dict[str, Any]:
    rgb_specs = (
        ("/observations/rgb/top", None, "rgb_top.webp"),
        ("/observations/rgb/side", None, "rgb_side.webp"),
        ("/observations/rgb/wrist", 0, "rgb_wrist1.webp"),
        ("/observations/rgb/wrist", 1, "rgb_wrist2.webp"),
    )
    for path, sensor_axis, filename in rgb_specs:
        values = read_sampled(h5[path], indices)
        if sensor_axis is not None:
            values = values[:, sensor_axis]
        contact_sheet(values, indices, nominal_hz, assets_dir / filename)
    tactile_rgb = read_sampled(
        h5["/observations/tactile_images/rgb"],
        indices,
    )
    paired_contact_sheet(
        tactile_rgb,
        indices,
        nominal_hz,
        assets_dir / "tactile_rgb_pair.webp",
        transform=lambda frame: frame[..., ::-1],
    )

    depth_specs = (
        ("/observations/depth/top", None, "depth_top.webp"),
        ("/observations/depth/side", None, "depth_side.webp"),
        ("/observations/depth/wrist", 0, "depth_wrist1.webp"),
        ("/observations/depth/wrist", 1, "depth_wrist2.webp"),
    )
    depth_values: list[np.ndarray] = []
    for path, sensor_axis, _filename in depth_specs:
        values = read_sampled(h5[path], indices)
        if sensor_axis is not None:
            values = values[:, sensor_axis]
        depth_values.append(values)
    depth_low, depth_high, all_zero = depth_limits(depth_values)
    if all_zero:
        warnings.append("all sampled depth pixels are zero")
    transform = depth_transform(depth_low, depth_high)
    for values, (_path, _sensor_axis, filename) in zip(
        depth_values, depth_specs, strict=True
    ):
        contact_sheet(
            values,
            indices,
            nominal_hz,
            assets_dir / filename,
            transform=transform,
        )

    force = read_sampled(h5["/observations/tactile/force"], indices)
    left_force = force[:, 0]
    right_force = force[:, 1]
    quiver_limit, color_limit = tactile_scales(left_force, right_force)
    plot_paired_tactile_quiver(
        left_force,
        right_force,
        indices,
        nominal_hz,
        quiver_limit,
        color_limit,
        assets_dir / "tactile_force_pair.png",
    )

    transforms = np.asarray(h5["/observations/robot_state/O_T_EE"][...])
    velocity = np.asarray(h5["/observations/robot_state/O_dP_EE"][...])
    plot_ee_trajectory(transforms, velocity, assets_dir / "ee_trajectory.png")

    return {
        "depth_millimeter": {
            "low": depth_low,
            "high": depth_high,
            "all_zero": all_zero,
        },
        "tactile_force": {
            "quiver_reference": quiver_limit,
            "color_abs_limit": color_limit,
        },
    }


def _publish_failure(
    source: Path,
    final_dir: Path,
    source_record: dict[str, Any],
    attrs: dict[str, Any],
    errors: list[str],
    warnings: list[str],
    sample_count: int,
    demo_id: str,
    result_path: Path | None,
    *,
    signature_inputs: dict[str, Any] | None = None,
    report_signature: str | None = None,
    nonfinite_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    staging = create_staging_dir(final_dir)
    try:
        assets_dir = staging / "assets"
        assets_dir.mkdir()
        shutil.copyfile(STATIC_ROOT / "report.css", assets_dir / "report.css")
        parameters = _rendering_parameters(sample_count)
        if signature_inputs is None:
            signature_inputs = {
                "source": source_record,
                "schema_version": attrs.get("schema_version"),
                "renderer_version": RENDERER_VERSION,
                "rendering_parameters": parameters,
            }
        if report_signature is None:
            report_signature = signature(signature_inputs)
        manifest = {
            "status": "failed",
            "demo_id": demo_id,
            "source": source_record,
            "attrs": attrs,
            "renderer_version": RENDERER_VERSION,
            "schema_version": attrs.get("schema_version"),
            "rendering_parameters": parameters,
            "sample_indices": [],
            "signature_inputs": signature_inputs,
            "signature": report_signature,
            "warnings": warnings,
            "errors": errors,
            "nonfinite_counts": nonfinite_counts or {},
            "spatial_scales": {},
            "assets": FAILURE_ASSETS,
        }
        _write_demo_files(staging, manifest)
        publish_directory(staging, final_dir)
    except Exception as publication_error:
        if staging.exists():
            shutil.rmtree(staging)
        errors = [*errors, f"failure report publication failed: {publication_error}"]
    payload = _result(
        "failed",
        source,
        final_dir,
        demo_id,
        "; ".join(errors),
    )
    _write_result(result_path, payload)
    return payload


def _write_demo_files(staging: Path, manifest: dict[str, Any]) -> None:
    write_json_atomic(staging / "manifest.json", manifest)
    template = _jinja().get_template("demo.html.j2")
    html = template.render(report=manifest)
    (staging / "index.html").write_text(html, encoding="utf-8")
