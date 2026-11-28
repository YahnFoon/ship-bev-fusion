# Ship BEV Fusion

Ship BEV Fusion segments ships in bird's-eye view (BEV) from four synchronized
cameras. Mask2Former estimates a ship mask for each view. The fusion model
weights the RGB inputs with these masks, projects their features onto the water
plane, and predicts the BEV mask with deformable attention.

The repository includes the adapted MVDeTr modules, training configurations,
inference code, and safety-oriented metric scripts. Download the
[trained weights](https://github.com/YahnFoon/ship-bev-fusion/releases/tag/weights-v1.0)
and [indoor dataset](https://github.com/YahnFoon/ship-bev-fusion/releases/tag/dataset-v1.0)
to run the experiments. See the [installation instructions](docs/INSTALL.md).

| Material | Public access |
|---|---|
| Main method, adapted fusion modules and three-seed configs | This repository |
| Indoor videos, masks and calibration | [Dataset v1.0](https://github.com/YahnFoon/ship-bev-fusion/releases/tag/dataset-v1.0) |
| Condition IDs and retained frames for each subset | [Fixed splits](data/indoor/splits) |
| Three trained joint models and two Stage 1 initialization checkpoints | [Weights v1.0](https://github.com/YahnFoon/ship-bev-fusion/releases/tag/weights-v1.0) |
| ETD, ship–pier clearance, radial/tangential and heading errors | [Metric scripts and commands](docs/EVALUATION.md#safety-oriented-metrics) |

The weights use a non-commercial research/evaluation license. Code and dataset
licenses are listed in [Licensing](LICENSING.md).
See [released materials and verification scope](docs/AVAILABILITY.md) for the
complete availability statement.

## Data

The indoor dataset contains synchronized videos, COCO RLE masks, camera
calibration, and fixed splits for three water heights. Download the archives or
point the configs to a local copy using the [dataset instructions](data/README.md).

| Water height | Split | Conditions | Retained frames |
|---|---|---:|---:|
| 81.5 mm (`water9`) | Train | 76 | 13,434 |
| 81.5 mm (`water9`) | Validation | 9 | 1,742 |
| 81.5 mm (`water9`) | Test | 9 | 1,530 |
| 101.5 mm (`water11`) | Test | 93 | 20,749 |
| 121.5 mm (`water13`) | Test | 92 | 20,292 |

## Running the code

- [Installation](docs/INSTALL.md)
- [Training](docs/TRAINING.md)
- [Inference and evaluation](docs/EVALUATION.md)
- [Checkpoint paths](weights/README.md)

## Acknowledgments

We thank Yunzhong Hou and Liang Zheng for sharing
[MVDeTr](https://github.com/hou-yz/MVDeTr). Our BEV fusion stage builds on their
work, including the deformable fusion module, reference-point generation,
camera projection helpers, and ResNet-18 backbone. See their
[ACM Multimedia 2021 paper](https://doi.org/10.1145/3474085.3475310).

The fusion stage uses attention operators from
[Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR).
The image segmentation front end uses [MMDetection](https://github.com/open-mmlab/mmdetection).

See [Licensing](LICENSING.md) for code and dataset terms.
