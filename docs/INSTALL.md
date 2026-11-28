# Installation

Run commands from the repository root on Linux or WSL. The paper training
environment used Python 3.8, PyTorch 2.4.0, Torchvision 0.19.0, CUDA 12.1,
MMCV 2.1.0, MMDetection 3.3.0, and MMEngine 0.10.7.

```bash
conda create -n ship-bev python=3.8 -y
conda activate ship-bev
python -m pip install torch==2.4.0 torchvision==0.19.0 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Dataset preparation, RGB caching and saved-prediction evaluation use the
dependencies above. Run `python -m unittest evaluation.test_statistics`
to check the statistical routines.

## Mask2Former and joint fusion

For GPU runs, build MMCV with the CUDA toolkit matching the PyTorch build.
Then install MMDetection.

```bash
python -m pip install ninja psutil packaging wheel
MMCV_WITH_OPS=1 python -m pip install --no-build-isolation \
  --no-binary mmcv mmcv==2.1.0
python -m pip install mmdet==3.3.0
```

The adapted MVDeTr implementation is included under
`MVDeTr/multiview_detector/`. It provides the fusion backbone, projection,
reference maps and deformable world-feature transformer. Source provenance
and component terms are recorded in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

For CUDA fusion, build the included attention operator with the same toolkit
and interpreter.

```bash
python -m pip install --no-build-isolation ./MVDeTr/multiview_detector/models/ops
```

The fusion backbone uses `pretrained: false` in the paper configurations.
Inference loads all model parameters from one
[Ship BEV Fusion checkpoint](../weights/README.md).
Extract the [indoor dataset](../data/README.md) and weights in the repository
root, or configure their paths explicitly.

Training selects the custom fusion kernel and the PyTorch implementation of
Mask2Former attention. `inference.py --device cpu` also uses PyTorch for fusion
attention, so it can run without the custom fusion extension. CPU inference
still imports MMCV and MMDetection.
