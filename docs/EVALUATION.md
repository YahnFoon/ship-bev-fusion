# Inference and evaluation

Run from the repository root. Inference requires the
[environment](INSTALL.md#mask2former-and-joint-fusion), the
[indoor dataset](../data/README.md), and a joint [checkpoint](../weights/README.md).

```bash
python inference.py --config configs/evaluation/ours_water9.yaml \
  --checkpoint weights/ours/seed20260510.pt \
  --split test --output outputs/ours/seed20260510/water9
```

For a single-frame CPU check, add `--device cpu --max-frames 1` and use a new
output directory. For cross-water evaluation, keep the checkpoint and use
`ours_water11.yaml` or `ours_water13.yaml` to set the corresponding calibration
plane.

The evaluator reads masks and scores from the export and calibration from the
dataset. Use `--method` to pass the inference output directory. The prediction
manifest records NPZ paths relative to that directory.

```bash
python -m scripts.evaluate_indoor_20260510_saved_predictions \
  --method ours=outputs/ours/seed20260510/water9 \
  --data-root data/indoor --splits test \
  --output-dir outputs/ours/seed20260510/water9_metrics

python -m evaluation.condition_ap \
  --prediction-root outputs/ours/seed20260510/water9 \
  --method ours --metrics-dir outputs/ours/seed20260510/water9_metrics \
  --output outputs/ours/seed20260510/water9_condition_ap
```

The evaluator reports overlap, contour, centroid, clearance, heading and
COCO AP metrics. The condition AP command reports per-condition and pooled
COCO AP. Both pair predictions and reference masks by condition and frame index.

The `run_config_resolved.json` files record paths from the machine that ran
inference or evaluation. Replace private paths before sharing these files. Use
`--data-root` to point evaluation at the recipient's dataset copy.

## Safety-oriented metrics

The [saved-prediction evaluator](../scripts/evaluate_indoor_20260510_saved_predictions.py)
implements the five safety-oriented quantities reported for the main method.

| Quantity | Output field | Implementation |
|---|---|---|
| Equivalent trajectory distance (ETD), mm | `equivalent_distance_mm` at condition level | `trajectory_equivalent_distance` |
| Absolute ship–pier clearance error (SPC), mm | `clearance_abs_error_mm` | `evaluate_samples`, using a virtual pier from `compute_pier_geometry` |
| Absolute radial clearance-vector error, mm | `clearance_abs_radial_error_mm` | `radial_tangential_error` |
| Absolute tangential clearance-vector error, mm | `clearance_abs_tangential_error_mm` | `radial_tangential_error` |
| Heading error, degrees | `heading_error_deg` | `motion_heading`, `heading_error` |

The same command above writes `frame_level_metrics.csv`,
`condition_level_metrics.csv`, and `method_summary_metrics.csv`.
ETD requires at least two matched valid centroid samples in a condition.
Heading uses temporal centroid displacement and reports validity per frame.

Evaluation uses millimetres, a 20 mm contour tolerance, and a virtual pier
300 mm long by 80 mm wide with a 100 mm outside gap relative to the GT view
footprint. The command-line options expose these settings. Radial and
tangential errors use the GT nearest-clearance vector as the reference axes.

Frame metrics are averaged within each condition and then equally across
conditions. Undefined quantities remain nonfinite and are excluded from their
metric's mean. Output tables retain sample counts, valid-trajectory coverage
and frame-level validity for interpreting these cases. A one-frame inference
check verifies the pipeline but provides insufficient trajectory samples for
ETD and heading.
