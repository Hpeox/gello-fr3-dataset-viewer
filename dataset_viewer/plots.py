"""Matplotlib and Pillow report assets."""

from __future__ import annotations

import os
import math
from pathlib import Path
from typing import Callable, Sequence

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/dataset-viewer-matplotlib")

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["path.simplify"] = False

from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .schema import valid_rotation_mask


GRID_COLUMNS = 5


def uniform_sample_indices(total_steps: int, count: int = 25) -> np.ndarray:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if count <= 0:
        raise ValueError("sample count must be positive")
    return np.rint(np.linspace(0, total_steps - 1, count)).astype(np.int64)


def read_sampled(dataset, indices: np.ndarray) -> np.ndarray:
    unique, inverse = np.unique(indices, return_inverse=True)
    values = np.asarray(dataset[unique.tolist()])
    return values[inverse]


def _save_svg(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_joint_comparison(
    time_s: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    first_label: str,
    second_label: str,
    title: str,
    path: Path,
) -> None:
    fig, axes = plt.subplots(7, 1, figsize=(13, 16), sharex=True)
    for joint, axis in enumerate(axes):
        axis.plot(time_s, first[:, joint], label=first_label, linewidth=1.0)
        axis.plot(time_s, second[:, joint], label=second_label, linewidth=1.0)
        axis.set_ylabel(f"J{joint}")
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    _save_svg(fig, path)


def plot_components(
    time_s: np.ndarray,
    values: np.ndarray,
    labels: Sequence[str],
    title: str,
    path: Path,
) -> None:
    fig, axes = plt.subplots(len(labels), 1, figsize=(13, 2.15 * len(labels)), sharex=True)
    axes = np.atleast_1d(axes)
    for component, (axis, label) in enumerate(zip(axes, labels, strict=True)):
        axis.plot(time_s, values[:, component], linewidth=1.0)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)
    _save_svg(fig, path)


def plot_wrench(time_s: np.ndarray, wrench: np.ndarray, path: Path) -> None:
    force_norm = np.linalg.norm(wrench[:, :3], axis=1)
    torque_norm = np.linalg.norm(wrench[:, 3:], axis=1)
    values = np.column_stack((wrench, force_norm, torque_norm))
    labels = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz", "||F||", "||T||")
    plot_components(time_s, values, labels, "FT300S wrench", path)


def map_gripper_command(command: np.ndarray) -> np.ndarray:
    return (1.0 - np.asarray(command, dtype=np.float64)) * 255.0


def plot_gripper(
    time_s: np.ndarray,
    command: np.ndarray,
    gpo: np.ndarray,
    gcu: np.ndarray,
    path: Path,
) -> None:
    mapped_command = map_gripper_command(command)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(13, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    axes[0].plot(
        time_s,
        gpo,
        label="gPO",
        linewidth=1.2,
    )
    axes[0].plot(
        time_s,
        mapped_command,
        label="mapped command = (1 - command) × 255",
        linewidth=1.0,
        alpha=0.85,
    )
    axes[0].set_ylabel("Gripper position (0–255)")
    axes[0].set_ylim(0, 255)
    axes[0].legend(loc="upper right")
    axes[1].step(time_s, gcu, where="post", linewidth=1.0)
    axes[1].set_ylabel("gCU")
    axes[1].set_xlabel("Time (s)")
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle("Gripper mapped command, position, and state")
    _save_svg(fig, path)


def plot_force_resultant(
    time_s: np.ndarray,
    values: np.ndarray,
    path: Path,
) -> None:
    fig, axes = plt.subplots(6, 1, figsize=(13, 14), sharex=True)
    for component, axis in enumerate(axes):
        axis.plot(time_s, values[:, 0, component], label="left", linewidth=1.0)
        axis.plot(time_s, values[:, 1, component], label="right", linewidth=1.0)
        axis.set_ylabel(f"C{component}")
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Tactile force_resultant")
    _save_svg(fig, path)


def contact_sheet(
    frames: np.ndarray,
    indices: np.ndarray,
    nominal_hz: float,
    path: Path,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    images = []
    for frame in frames:
        rendered = transform(frame) if transform else frame
        images.append(Image.fromarray(np.asarray(rendered, dtype=np.uint8), mode="RGB"))
    tile_width = max(image.width for image in images)
    tile_height = max(image.height for image in images) + 28
    grid_rows = math.ceil(len(images) / GRID_COLUMNS)
    canvas = Image.new(
        "RGB",
        (GRID_COLUMNS * tile_width, grid_rows * tile_height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for slot, (image, frame_index) in enumerate(zip(images, indices, strict=True)):
        row, column = divmod(slot, GRID_COLUMNS)
        x = column * tile_width
        y = row * tile_height
        canvas.paste(image, (x, y))
        label = f"frame {int(frame_index)} | ~{float(frame_index) / nominal_hz:.2f}s"
        draw.text((x + 5, y + image.height + 6), label, fill="black", font=font)
    canvas.save(path, format="WEBP", quality=88, method=6)


def paired_contact_sheet(
    paired_frames: np.ndarray,
    indices: np.ndarray,
    nominal_hz: float,
    path: Path,
    sensor_names: tuple[str, str] = ("left", "right"),
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    paired_images = []
    font = ImageFont.load_default()
    for pair in paired_frames:
        sensor_images = [
            Image.fromarray(
                np.asarray(transform(frame) if transform else frame, dtype=np.uint8),
                mode="RGB",
            )
            for frame in pair
        ]
        if sensor_images[0].size != sensor_images[1].size:
            raise ValueError("paired contact-sheet images must have matching sizes")
        width, height = sensor_images[0].size
        combined = Image.new("RGB", (width * 2, height + 22), "white")
        draw = ImageDraw.Draw(combined)
        for sensor_index, (image, sensor_name) in enumerate(
            zip(sensor_images, sensor_names, strict=True)
        ):
            x = sensor_index * width
            combined.paste(image, (x, 22))
            draw.text((x + 5, 6), sensor_name, fill="black", font=font)
        paired_images.append(np.asarray(combined))
    contact_sheet(
        np.asarray(paired_images),
        indices,
        nominal_hz,
        path,
    )


def depth_limits(depth_sets: Sequence[np.ndarray]) -> tuple[float, float, bool]:
    nonzero = [values[values > 0] for values in depth_sets]
    nonzero = [values for values in nonzero if values.size]
    if not nonzero:
        return 0.0, 1.0, True
    combined = np.concatenate(nonzero)
    low, high = np.percentile(combined, [1.0, 99.0])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(np.min(combined))
        high = float(np.max(combined))
    if high <= low:
        high = low + 1.0
    return float(low), float(high), False


def depth_transform(low: float, high: float) -> Callable[[np.ndarray], np.ndarray]:
    cmap = colormaps["turbo"]

    def transform(frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame, dtype=np.float32)
        normalized = np.clip((frame - low) / (high - low), 0.0, 1.0)
        rgb = (cmap(normalized)[..., :3] * 255.0).astype(np.uint8)
        rgb[frame == 0] = 0
        return rgb

    return transform


def tactile_scales(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    combined = np.concatenate((left.reshape(-1, 3), right.reshape(-1, 3)), axis=0)
    magnitude = np.linalg.norm(combined[:, :2], axis=1)
    quiver_limit = float(np.percentile(magnitude, 99.0)) if magnitude.size else 1.0
    color_limit = float(np.percentile(np.abs(combined[:, 2]), 99.0))
    return max(quiver_limit, 1e-6), max(color_limit, 1e-6)


def plot_paired_tactile_quiver(
    left_frames: np.ndarray,
    right_frames: np.ndarray,
    indices: np.ndarray,
    nominal_hz: float,
    quiver_limit: float,
    color_limit: float,
    path: Path,
) -> None:
    if len(left_frames) != len(right_frames):
        raise ValueError("left/right tactile frame counts must match")
    grid_rows = math.ceil(len(left_frames) / GRID_COLUMNS)
    fig = plt.figure(figsize=(24, 4.6 * grid_rows))
    outer = fig.add_gridspec(
        grid_rows,
        GRID_COLUMNS,
        left=0.025,
        right=0.93,
        bottom=0.03,
        top=0.95,
        hspace=0.18,
        wspace=0.12,
    )
    y, x = np.mgrid[0:35, 0:20]
    for slot, (left_frame, right_frame, frame_index) in enumerate(
        zip(
            left_frames,
            right_frames,
            indices,
            strict=True,
        )
    ):
        row, column = divmod(slot, GRID_COLUMNS)
        inner = outer[row, column].subgridspec(1, 2, wspace=0.04)
        axes = (
            fig.add_subplot(inner[0, 0]),
            fig.add_subplot(inner[0, 1]),
        )
        for axis, frame, sensor_name in zip(
            axes,
            (left_frame, right_frame),
            ("left", "right"),
            strict=True,
        ):
            axis.quiver(
                x,
                y,
                frame[..., 0],
                frame[..., 1],
                frame[..., 2],
                cmap="coolwarm",
                clim=(-color_limit, color_limit),
                angles="xy",
                scale_units="xy",
                scale=quiver_limit * 2.5,
                width=0.004,
                pivot="middle",
            )
            axis.set_xlim(-1, 20)
            axis.set_ylim(35, -1)
            axis.set_aspect("equal")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(sensor_name, fontsize=7, pad=2)
        axes[0].text(
            1.02,
            1.12,
            f"frame {int(frame_index)} | ~{float(frame_index) / nominal_hz:.2f}s",
            transform=axes[0].transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    total_slots = grid_rows * GRID_COLUMNS
    for slot in range(len(left_frames), total_slots):
        row, column = divmod(slot, GRID_COLUMNS)
        empty_axis = fig.add_subplot(outer[row, column])
        empty_axis.set_visible(False)
    fig.suptitle(
        "Tactile force vector fields: left and right paired per sampled frame "
        "(shared vector/color scales)"
    )
    colorbar_axis = fig.add_axes([0.95, 0.15, 0.012, 0.7])
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(
            norm=Normalize(vmin=-color_limit, vmax=color_limit),
            cmap="coolwarm",
        ),
        cax=colorbar_axis,
    )
    colorbar.set_label("force component 2")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _even_indices(length: int, maximum: int) -> np.ndarray:
    count = min(length, maximum)
    return np.unique(np.rint(np.linspace(0, length - 1, count)).astype(np.int64))


def plot_ee_trajectory(
    transforms: np.ndarray,
    velocity: np.ndarray,
    path: Path,
) -> None:
    positions = transforms[:, :3, 3]
    fig = plt.figure(figsize=(14, 12))
    axis = fig.add_subplot(111, projection="3d")
    axis.plot(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        linewidth=1.3,
        label="trajectory",
    )
    marker_indices = _even_indices(len(positions), 200)
    axis.scatter(
        positions[marker_indices, 0],
        positions[marker_indices, 1],
        positions[marker_indices, 2],
        s=7,
        alpha=0.65,
        label="sampled markers",
    )

    arrow_indices = _even_indices(len(positions), 40)
    arrow_vectors = np.asarray(velocity[arrow_indices, :3], dtype=np.float64)
    magnitudes = np.linalg.norm(arrow_vectors, axis=1)
    finite_positive = magnitudes[np.isfinite(magnitudes) & (magnitudes > 0)]
    trajectory_span = np.ptp(positions, axis=0)
    target_length = max(float(np.max(trajectory_span)) * 0.08, 1e-4)
    if finite_positive.size:
        reference = float(np.percentile(finite_positive, 95.0))
        if reference > 0:
            arrow_vectors = (
                arrow_vectors
                / np.maximum(magnitudes[:, None], reference)
                * target_length
            )
            axis.quiver(
                positions[arrow_indices, 0],
                positions[arrow_indices, 1],
                positions[arrow_indices, 2],
                arrow_vectors[:, 0],
                arrow_vectors[:, 1],
                arrow_vectors[:, 2],
                color="tab:orange",
                linewidth=0.7,
                arrow_length_ratio=0.25,
                label="linear velocity",
            )

    rotation_ok = valid_rotation_mask(transforms)
    valid_indices = np.flatnonzero(rotation_ok)
    if valid_indices.size:
        selected = valid_indices[_even_indices(len(valid_indices), 8)]
        frame_length = max(float(np.max(trajectory_span)) * 0.04, 1e-4)
        colors = ("red", "green", "blue")
        for index in selected:
            origin = positions[index]
            rotation = transforms[index, :3, :3]
            for component, color in enumerate(colors):
                vector = rotation[:, component] * frame_length
                axis.quiver(
                    origin[0],
                    origin[1],
                    origin[2],
                    vector[0],
                    vector[1],
                    vector[2],
                    color=color,
                    linewidth=0.8,
                    arrow_length_ratio=0.2,
                )

    finite_positions = positions[np.all(np.isfinite(positions), axis=1)]
    if finite_positions.size:
        minimum = finite_positions.min(axis=0)
        maximum = finite_positions.max(axis=0)
        center = (minimum + maximum) / 2.0
        radius = max(float(np.max(maximum - minimum)) / 2.0, 1e-4)
        axis.set_xlim(center[0] - radius, center[0] + radius)
        axis.set_ylim(center[1] - radius, center[1] + radius)
        axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_xlabel("X (m)")
    axis.set_ylabel("Y (m)")
    axis.set_zlabel("Z (m)")
    axis.set_title("End-effector trajectory")
    axis.legend(loc="upper right")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
