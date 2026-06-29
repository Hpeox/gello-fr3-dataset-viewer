for task_dir in /data/external/DATASET/{16mm-peg-in-hole,gear-insert-big2small}; do
  DatasetViewer/render_batch.sh \
    --input-dir "$task_dir" \
    --output-dir "$task_dir"/report \
    --workers 4
done