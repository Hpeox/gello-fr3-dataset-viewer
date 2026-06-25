#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="gello-dataset-viewer"
INPUT_DIR=""
OUTPUT_DIR=""
WORKERS=4
PYTHON_BIN=""
RECURSIVE=0
FORCE=0
DRY_RUN=0
FAILURES=0

usage() {
  cat <<'EOF'
Usage:
  DatasetViewer/render_batch.sh --input-dir PATH --output-dir PATH [options]

Options:
  --workers N       Maximum concurrent one-demo renderer processes. Default: 4.
  --python PATH     Python executable. Default: gello-dataset-viewer Conda env.
  --recursive       Recursively scan --input-dir for .h5 files.
  --force           Rebuild reports even when the manifest signature matches.
  --dry-run         Print the resolved task list without rendering.
  -h, --help        Show this help.
EOF
}

die() {
  echo "[ERROR] $*" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input-dir)
      [[ $# -ge 2 ]] || die "--input-dir requires a value"
      INPUT_DIR="$2"
      shift 2
      ;;
    --output-dir)
      [[ $# -ge 2 ]] || die "--output-dir requires a value"
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --workers)
      [[ $# -ge 2 ]] || die "--workers requires a value"
      WORKERS="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || die "--python requires a value"
      PYTHON_BIN="$2"
      shift 2
      ;;
    --recursive)
      RECURSIVE=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument: $1"
      ;;
  esac
done

[[ -n "$INPUT_DIR" ]] || die "--input-dir is required"
[[ -n "$OUTPUT_DIR" ]] || die "--output-dir is required"
[[ "$WORKERS" =~ ^[0-9]+$ ]] || die "--workers must be an integer"
((WORKERS >= 1)) || die "--workers must be at least 1"
[[ -d "$INPUT_DIR" ]] || die "input directory does not exist: $INPUT_DIR"

INPUT_DIR="$(cd -- "$INPUT_DIR" && pwd -P)"
mkdir -p -- "$OUTPUT_DIR" || die "cannot create output directory: $OUTPUT_DIR"
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR" && pwd -P)"

if [[ -z "$PYTHON_BIN" ]]; then
  CONDA_BIN="$(command -v conda || true)"
  [[ -n "$CONDA_BIN" ]] || die "conda is unavailable; create the environment with: conda env create -f ${SCRIPT_DIR}/environment.yml"
  if ! PYTHON_BIN="$("$CONDA_BIN" run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)' 2>/dev/null)"; then
    die "Conda environment ${ENV_NAME} is unavailable; run: conda env create -f ${SCRIPT_DIR}/environment.yml"
  fi
  PYTHON_BIN="${PYTHON_BIN//$'\r'/}"
  PYTHON_BIN="${PYTHON_BIN//$'\n'/}"
fi
[[ -x "$PYTHON_BIN" ]] || die "python executable not found or not executable: $PYTHON_BIN"

if ((RECURSIVE)); then
  mapfile -d '' -t FILES < <(find "$INPUT_DIR" -type f -name '*.h5' -print0 | sort -z)
else
  mapfile -d '' -t FILES < <(find "$INPUT_DIR" -maxdepth 1 -type f -name '*.h5' -print0 | sort -z)
fi

if ((${#FILES[@]} == 0)); then
  die "no .h5 files found under: $INPUT_DIR"
fi

if ((DRY_RUN)); then
  echo "[INFO] python=$PYTHON_BIN workers=$WORKERS inputs=${#FILES[@]}"
  for file in "${FILES[@]}"; do
    relative="${file#"$INPUT_DIR"/}"
    echo "$file -> $OUTPUT_DIR/demos/${relative%.h5}"
  done
  exit 0
fi

RUN_ID="run_$(date +%Y%m%d_%H%M%S)_$$"
RUN_DIR="$OUTPUT_DIR/runs/$RUN_ID"
LOG_DIR="$RUN_DIR/logs"
RESULTS_DIR="$RUN_DIR/results"
mkdir -p -- "$LOG_DIR" "$RESULTS_DIR"

echo "[INFO] run_dir=$RUN_DIR python=$PYTHON_BIN workers=$WORKERS inputs=${#FILES[@]}"

active=0
for index in "${!FILES[@]}"; do
  file="${FILES[$index]}"
  relative="${file#"$INPUT_DIR"/}"
  demo_output="$OUTPUT_DIR/demos/${relative%.h5}"
  task_id="$(printf '%06d' "$index")"
  "$PYTHON_BIN" -c \
    'import json,sys; from pathlib import Path; source,out,result=sys.argv[1:]; Path(result).write_text(json.dumps({"status":"failed","input_path":source,"output_dir":out,"report_path":str(Path(out)/"index.html"),"manifest_path":str(Path(out)/"manifest.json"),"demo_id":Path(source).stem,"error":"renderer did not produce a final result"}, indent=2)+"\n", encoding="utf-8")' \
    "$file" "$demo_output" "$RESULTS_DIR/$task_id.json"
  command=(
    "$PYTHON_BIN"
    "$SCRIPT_DIR/render_demo.py"
    --input "$file"
    --output-dir "$demo_output"
    --result-json "$RESULTS_DIR/$task_id.json"
  )
  if ((FORCE)); then
    command+=(--force)
  fi
  "${command[@]}" >"$LOG_DIR/$task_id.log" 2>&1 &
  ((active += 1))
  if ((active >= WORKERS)); then
    if ! wait -n; then
      FAILURES=1
    fi
    ((active -= 1))
  fi
done

while ((active > 0)); do
  if ! wait -n; then
    FAILURES=1
  fi
  ((active -= 1))
done

if ! "$PYTHON_BIN" "$SCRIPT_DIR/build_index.py" \
  --output-root "$OUTPUT_DIR" \
  --results-dir "$RESULTS_DIR" \
  >"$RUN_DIR/index.log" 2>&1; then
  echo "[ERROR] index generation failed; log: $RUN_DIR/index.log" >&2
  exit 1
fi

cp -- "$OUTPUT_DIR/index_manifest.json" "$RUN_DIR/batch_manifest.json"

if "$PYTHON_BIN" -c \
  'import json,sys; data=json.load(open(sys.argv[1])); raise SystemExit(1 if data["counts"]["failed"] else 0)' \
  "$OUTPUT_DIR/index_manifest.json"; then
  :
else
  FAILURES=1
fi

echo "[INFO] report=$OUTPUT_DIR/index.html run_dir=$RUN_DIR"
if ((FAILURES)); then
  echo "[WARN] one or more demos failed; inspect $LOG_DIR and $OUTPUT_DIR/index.html" >&2
  exit 1
fi
