# Third-party notices

The project includes source from MVDeTr at revision
`66cae15382066ef009780fd1891543f5d5bdc75d`. Its authors added MIT licensing and
component notices at revision `7c901bc30dd4caba07ab3e37790c50e2b12afbd1`.
The code changes in these two revisions are identical. We retain the project
adaptations used for the paper.

| Source | Terms and attribution |
|---|---|
| Original MVDeTr source | Copyright 2021 MVDeTr contributors. [MIT license](MVDeTr/LICENSE). |
| `models/deformable_transformer.py` and `models/ops/` under `MVDeTr/multiview_detector/` | Adapted from Deformable DETR, copyright 2020 SenseTime, under [Apache-2.0](LICENSES/Apache-2.0.txt). Original source headers and [operator license](MVDeTr/multiview_detector/models/ops/LICENSE) are retained. |
| `models/transformer.py` and positional encoding in `models/trans_world_feat.py` | Adapted from DETR, copyright Facebook, Inc. and its affiliates, under [Apache-2.0](LICENSES/DETR-Apache-2.0.txt). DETR also credits [PyTorch](LICENSES/PyTorch.txt). |
| `models/resnet.py` | Adapted from Torchvision, copyright Soumith Chintala 2016, under [BSD-3-Clause](LICENSES/Torchvision-BSD-3-Clause.txt). |
| `configs/stage1.py` | Adapted from MMDetection under Apache-2.0. |

Our changes add 12-point reference maps, batched embeddings and projection
support, configurable attention layers, and attention backend/export support.
The modified files identify their source and changes.

The complete upstream notices are available in the
[MVDeTr repository](https://github.com/hou-yz/MVDeTr/blob/7c901bc30dd4caba07ab3e37790c50e2b12afbd1/THIRD_PARTY_NOTICES.md).
