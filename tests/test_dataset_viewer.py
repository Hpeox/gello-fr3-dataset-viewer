from __future__ import annotations

import json
import subprocess
from pathlib import Path

import hdf5plugin  # noqa: F401
import h5py
import numpy as np
from PIL import Image

from dataset_viewer import renderer
from dataset_viewer.indexing import build_index
from dataset_viewer.plots import (
    depth_limits,
    map_gripper_command,
    paired_contact_sheet,
    tactile_scales,
    uniform_sample_indices,
)
from dataset_viewer.schema import DATASETS, validate_hdf5


def make_hdf5(path: Path, total_steps: int = 2) -> None:
    with h5py.File(path, "w") as h5:
        h5.attrs["demo_id"] = path.stem
        h5.attrs["success"] = True
        h5.attrs["total_steps"] = total_steps
        h5.attrs["schema_version"] = "v0.2"
        h5.attrs["nominal_hz"] = 30.0
        h5.attrs["task_name"] = "test-task"
        h5.attrs["language_instruction"] = "Inspect the test demo"
        h5.attrs["spatial_chunk_t"] = min(8, total_steps)
        h5.attrs["lowdim_chunk_t"] = min(512, total_steps)
        h5.attrs["compression"] = "zstd"
        h5.attrs["compression_level"] = 12

        for dataset_path, (dtype, shape_spec) in DATASETS.items():
            shape = tuple(
                total_steps if item == "T" else int(item) for item in shape_spec
            )
            h5.create_dataset(dataset_path, shape=shape, dtype=dtype)

        text_dtype = h5py.string_dtype("utf-8")
        h5["/observations/rgb/wrist"].attrs["camera_names"] = np.asarray(
            ["wrist1", "wrist2"], dtype=text_dtype
        )
        h5["/observations/depth/wrist"].attrs["camera_names"] = np.asarray(
            ["wrist1", "wrist2"], dtype=text_dtype
        )
        for dataset_path in (
            "/observations/tactile_images/rgb",
            "/observations/tactile/force",
            "/observations/tactile/force_norm",
            "/observations/tactile/force_resultant",
        ):
            h5[dataset_path].attrs["sensor_names"] = np.asarray(
                ["left", "right"], dtype=text_dtype
            )
        for dataset_path in (
            "/observations/depth/top",
            "/observations/depth/side",
            "/observations/depth/wrist",
        ):
            h5[dataset_path].attrs["unit"] = "millimeter"
            h5[dataset_path].attrs["encoding"] = (
                "aligned_depth_to_color_uint16"
            )

        transforms = np.repeat(np.eye(4)[None, ...], total_steps, axis=0)
        transforms[:, 0, 3] = np.linspace(0.0, 0.1, total_steps)
        h5["/observations/robot_state/O_T_EE"][...] = transforms


def test_schema_accepts_complete_v02_fixture(tmp_path):
    source = tmp_path / "demo.h5"
    make_hdf5(source)
    with h5py.File(source, "r") as h5:
        result = validate_hdf5(h5)
    assert result.ok
    assert result.errors == []
    assert result.attrs["schema_version"] == "v0.2"


def test_schema_rejects_missing_dataset_and_bad_transform(tmp_path):
    source = tmp_path / "demo.h5"
    make_hdf5(source)
    with h5py.File(source, "r+") as h5:
        del h5["/actions/gello_q"]
        h5["/observations/robot_state/O_T_EE"][0, 3, 3] = 0.0
    with h5py.File(source, "r") as h5:
        result = validate_hdf5(h5)
    assert not result.ok
    assert any("missing dataset: /actions/gello_q" in item for item in result.errors)
    assert any("last-row validation failed" in item for item in result.errors)


def test_uniform_sample_indices_are_shared_and_allow_duplicates():
    indices = uniform_sample_indices(3, 25)
    assert len(indices) == 25
    assert indices[0] == 0
    assert indices[-1] == 2
    assert len(np.unique(indices)) == 3


def test_gripper_command_mapping_matches_gpo_scale():
    mapped = map_gripper_command(np.array([0.0, 0.25, 1.0]))
    np.testing.assert_allclose(mapped, [255.0, 191.25, 0.0])


def test_spatial_scale_helpers_use_combined_inputs():
    first = np.array([[[0, 1], [10, 20]]], dtype=np.uint16)
    second = np.array([[[30, 40], [50, 0]]], dtype=np.uint16)
    low, high, all_zero = depth_limits([first, second])
    assert not all_zero
    assert low < high
    assert low < 10
    assert high >= 40

    left = np.zeros((2, 35, 20, 3), dtype=np.float32)
    right = np.zeros_like(left)
    right[..., 0] = 3
    right[..., 1] = 4
    right[..., 2] = 7
    quiver_limit, color_limit = tactile_scales(left, right)
    assert quiver_limit == 5
    assert color_limit == 7


def test_paired_tactile_contact_sheet_places_sensors_side_by_side(tmp_path):
    frames = np.zeros((1, 2, 4, 3, 3), dtype=np.uint8)
    frames[0, 0, ..., 0] = 255
    frames[0, 1, ..., 1] = 255
    output = tmp_path / "paired.webp"
    paired_contact_sheet(
        frames,
        np.array([7], dtype=np.int64),
        30.0,
        output,
    )
    with Image.open(output) as image:
        assert image.width == 30
        left_pixel = image.getpixel((1, 23))
        right_pixel = image.getpixel((4, 23))
    assert left_pixel[0] > left_pixel[1]
    assert right_pixel[1] > right_pixel[0]


def test_paired_tactile_contact_sheet_can_convert_bgr_to_rgb(tmp_path):
    frames = np.zeros((1, 2, 4, 3, 3), dtype=np.uint8)
    frames[..., 0] = 255
    output = tmp_path / "paired_bgr.webp"
    paired_contact_sheet(
        frames,
        np.array([0], dtype=np.int64),
        30.0,
        output,
        transform=lambda frame: frame[..., ::-1],
    )
    with Image.open(output) as image:
        pixel = image.getpixel((1, 23))
    assert pixel[2] > pixel[0]


def _patch_fast_assets(monkeypatch):
    def fake_lowdim(_h5, _time_s, assets_dir):
        for relative in renderer.LOWDIM_ASSETS:
            (assets_dir / Path(relative).name).write_text(
                "<svg></svg>", encoding="utf-8"
            )

    def fake_spatial(_h5, _indices, _hz, assets_dir, _warnings):
        for relative in renderer.SPATIAL_ASSETS:
            (assets_dir / Path(relative).name).write_bytes(b"asset")
        return {
            "depth_millimeter": {"low": 0, "high": 1, "all_zero": True},
            "tactile_force": {"quiver_reference": 1, "color_abs_limit": 1},
        }

    monkeypatch.setattr(renderer, "_render_lowdim", fake_lowdim)
    monkeypatch.setattr(renderer, "_render_spatial", fake_spatial)


def test_renderer_incremental_rebuild_and_force_norm_exclusion(
    tmp_path, monkeypatch
):
    source = tmp_path / "demo with spaces.h5"
    output = tmp_path / "report"
    make_hdf5(source)
    _patch_fast_assets(monkeypatch)

    first = renderer.render_demo(source, output)
    assert first["status"] == "success"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sample_indices"] == uniform_sample_indices(2, 25).tolist()
    assert not any("force_norm" in asset for asset in manifest["assets"])
    assert "assets/tactile_rgb_pair.webp" in manifest["assets"]
    assert "assets/tactile_force_pair.png" in manifest["assets"]
    assert manifest["rendering_parameters"]["tactile_rgb_source_order"] == "bgr"
    assert manifest["rendering_parameters"]["tactile_rgb_output_order"] == "rgb"
    assert (
        manifest["rendering_parameters"]["gripper_command_mapping"]
        == "(1-command)*255"
    )
    assert not any("tactile_rgb_left" in asset for asset in manifest["assets"])
    assert not any("tactile_force_left" in asset for asset in manifest["assets"])

    second = renderer.render_demo(source, output)
    assert second["status"] == "unchanged"

    (output / "assets" / "rgb_top.webp").unlink()
    third = renderer.render_demo(source, output)
    assert third["status"] == "success"
    assert (output / "assets" / "rgb_top.webp").is_file()

    fourth = renderer.render_demo(source, output, force=True)
    assert fourth["status"] == "success"


def test_renderer_publishes_failure_report(tmp_path):
    source = tmp_path / "bad.h5"
    output = tmp_path / "report"
    make_hdf5(source)
    with h5py.File(source, "r+") as h5:
        h5["/observations/robot_state/O_T_EE"][0, 3, :] = [1, 0, 0, 0]

    result = renderer.render_demo(source, output)
    assert result["status"] == "failed"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert manifest["errors"]
    assert (output / "index.html").is_file()


def test_index_contains_success_unchanged_and_failed(tmp_path):
    output_root = tmp_path / "reports"
    results = output_root / "runs" / "run_test" / "results"
    results.mkdir(parents=True)
    for index, status in enumerate(("success", "unchanged", "failed")):
        demo_output = output_root / "demos" / f"demo_{index}"
        demo_output.mkdir(parents=True)
        (demo_output / "index.html").write_text(status, encoding="utf-8")
        (demo_output / "manifest.json").write_text(
            json.dumps(
                {
                    "status": "success" if status == "unchanged" else status,
                    "demo_id": f"demo_{index}",
                    "attrs": {
                        "task_name": "task",
                        "language_instruction": "instruction",
                    },
                    "errors": ["broken"] if status == "failed" else [],
                }
            ),
            encoding="utf-8",
        )
        (results / f"{index:06d}.json").write_text(
            json.dumps(
                {
                    "status": status,
                    "demo_id": f"demo_{index}",
                    "input_path": f"/input/demo_{index}.h5",
                    "output_dir": demo_output.as_posix(),
                }
            ),
            encoding="utf-8",
        )

    summary = build_index(output_root, results)
    assert summary["counts"] == {"success": 1, "unchanged": 1, "failed": 1}
    html = (output_root / "index.html").read_text(encoding="utf-8")
    assert "demo_0" in html
    assert "demo_1" in html
    assert "demo_2" in html


def test_batch_dry_run_handles_spaces(tmp_path):
    input_dir = tmp_path / "input data"
    output_dir = tmp_path / "output reports"
    input_dir.mkdir()
    (input_dir / "demo one.h5").touch()
    script = Path(__file__).resolve().parents[1] / "render_batch.sh"
    result = subprocess.run(
        [
            "bash",
            script.as_posix(),
            "--input-dir",
            input_dir.as_posix(),
            "--output-dir",
            output_dir.as_posix(),
            "--python",
            "/usr/bin/python3",
            "--dry-run",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert result.returncode == 0, result.stderr
    assert "demo one.h5" in result.stdout
    assert "demo one" in result.stdout
