# Released materials

Verified on 2026-11-28.

| Material | Location |
|---|---|
| Public code repository | [YahnFoon/ship-bev-fusion](https://github.com/YahnFoon/ship-bev-fusion) |
| Main method and adapted MVDeTr implementation | [MVDeTr/](../MVDeTr), [training/](../training), [inference.py](../inference.py) |
| Training and evaluation settings | [configs/](../configs) |
| Indoor videos, masks and calibration | [Dataset v1.0](https://github.com/YahnFoon/ship-bev-fusion/releases/tag/dataset-v1.0) |
| Fixed condition IDs and frame indices | [water9](../data/indoor/splits/water9.json), [water11](../data/indoor/splits/water11.json), [water13](../data/indoor/splits/water13.json) |
| Three trained joint models and two Stage 1 initialization models | [Weights v1.0](https://github.com/YahnFoon/ship-bev-fusion/releases/tag/weights-v1.0), [manifest](../weights/MANIFEST.json) |
| ETD, ship–pier clearance, radial/tangential and heading errors | [Evaluator](../scripts/evaluate_indoor_20260510_saved_predictions.py), [commands and definitions](EVALUATION.md#safety-oriented-metrics) |

The dataset release contains 28 ZIP archives, comprising metadata and
split-specific video/annotation archives. The retained synchronized frame
counts are 13,434 train, 1,742 validation and 1,530 test at 81.5 mm, and
20,749 and 20,292 test at 101.5 and 121.5 mm. The cross-water datasets have
empty training and validation subsets.

The weight release provides the three proposed-method checkpoints used for
the reported seeds and the two training initializers. The earlier pretraining
images and historical multiview data are outside the indoor dataset release.
The release scope covers the proposed method. Comparator implementations
and their trained checkpoints are outside this release.

The MVDeTr authors added MIT licensing and confirmed redistribution permission.
The bundled source retains its MIT, Apache and BSD component terms.
See [provenance](../licensing/mvdetr.json) and [licenses](../LICENSING.md).
The trained weights are licensed for non-commercial research and evaluation.

Release checks included anonymous dataset archive access, equality of the
downloaded split files to the tracked versions, file hashes and static
checkpoint metadata, three-frame reference-water inference and one-frame
inference at each elevated water level. All five safety-metric fields produced
finite results for the three-frame check. The first reference-water prediction
matched the earlier export. The five statistical regression tests passed.
These checks used an existing environment. A fresh environment build, full
training and full-split evaluation were outside this release check.
