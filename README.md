# DatasetViewer

DatasetViewer creates backend-free static inspection reports for DatasetBuilder
HDF5 schema `v0.3`. Each Python renderer invocation processes exactly one HDF5
file. Batch concurrency is provided only by the Bash wrapper launching
independent renderer processes.

The tool does not import `DatasetBuilder`, ROS 2, or the ROS system Python
environment.

## Environment

Create the isolated environment:

```bash
conda env create -f DatasetViewer/environment.yml
conda activate gello-dataset-viewer
```

Verify zstd HDF5 and WebP support:

```bash
python -c 'import hdf5plugin, h5py, numpy, PIL, matplotlib, jinja2; from PIL import features; assert h5py.h5z.filter_avail(32015); assert features.check("webp"); print("DatasetViewer environment OK")'
```

No ROS, FFmpeg, Flask, FastAPI, Node.js, or frontend build system is required.

On the current deployment machine, `/usr/bin/python3` already provides the
runtime packages and can be used directly:

```bash
DatasetViewer/render_batch.sh \
  --python /usr/bin/python3 \
  --input-dir /data/internal/DATASET \
  --output-dir /data/internal/DATASET/reports
```

The Conda environment remains the default for the batch wrapper because it
provides an isolated, reproducible dependency set. The system packages may be
older and are not controlled by this repository.

## Render one demo

```bash
python DatasetViewer/render_demo.py \
  --input /data/internal/DATASET/demo_xxx.h5 \
  --output-dir /data/internal/DATASET/reports/demos/demo_xxx
```

Use `--force` to ignore an unchanged successful report. Use `--sample-count`
to override the default 25 spatial sample positions.

## Render a batch

```bash
DatasetViewer/render_batch.sh \
  --input-dir /data/internal/DATASET \
  --output-dir /data/internal/DATASET/reports \
  --workers 4
```

The wrapper defaults to the executable inside the `gello-dataset-viewer`
Conda environment, even if the environment is not active. Override it only
when needed:

```bash
DatasetViewer/render_batch.sh \
  --python /custom/environment/bin/python \
  --input-dir /data/internal/DATASET \
  --output-dir /data/internal/DATASET/reports
```

Add `--recursive` to scan nested directories while preserving relative input
paths under `reports/demos/`. Filenames containing spaces are supported.

Each demo has an independent log and result JSON under
`reports/runs/<run-id>/`. A failed demo does not stop other renderers. The final
`reports/index.html` includes successful, unchanged, and failed items.

Tactile RGB and tactile force reports keep the 5x5 sampled-frame layout. Within
each sampled-frame cell, the left and right sensor views are placed side by
side for direct comparison. Tactile image payloads from
`/observations/tactile_images/bgr` are interpreted as BGR and converted to RGB
during report rendering; the source HDF5 file is not changed.

The gripper report maps the normalized command with
`mapped_command = (1 - command) * 255` and overlays it with `gPO` on a shared
0–255 axis. `gCU` remains in a separate state subplot.

## Output

```text
reports/
  index.html
  index_manifest.json
  static/
  demos/
    <relative-input-path>/
      index.html
      manifest.json
      assets/
  runs/
    <run-id>/
      batch_manifest.json
      index.log
      logs/
      results/
```

Open `reports/index.html` directly with a browser. Search and iframe navigation
work under `file://`; no server is required.

## Validation

```bash
conda run -n gello-dataset-viewer \
  python -m pytest DatasetViewer/tests/test_dataset_viewer.py

bash -n DatasetViewer/render_batch.sh
```
