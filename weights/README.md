# Trained weights

Download [ship-bev-fusion-weights-v1.0.zip](https://github.com/YahnFoon/ship-bev-fusion/releases/download/weights-v1.0/ship-bev-fusion-weights-v1.0.zip)
from the [weights release](https://github.com/YahnFoon/ship-bev-fusion/releases/tag/weights-v1.0).
Extract the archive in the repository root. It preserves the paths below.

| Path | Use |
|---|---|
| `weights/ours/seed20260510.pt` | Trained joint model for seed 20260510, selected epoch 16 |
| `weights/ours/seed20260511.pt` | Trained joint model for seed 20260511, selected epoch 22 |
| `weights/ours/seed20260512.pt` | Trained joint model for seed 20260512, selected epoch 23 |
| `weights/stage1_initializer.pth` | In-domain initialization for the independent Stage 1 experiments |
| `weights/stage1_reference.pth` | Shared Mask2Former initialization for joint BEV training, seed 4281387 |

Each joint checkpoint contains the Mask2Former and fusion parameters,
including the ResNet-18 backbone. Inference needs one joint checkpoint.
The Stage 1 checkpoint files support the recorded training initialization.

[MANIFEST.json](MANIFEST.json) records selected epochs, byte counts and
SHA-256 hashes. Verify extracted files from the repository root.

```bash
sha256sum -c weights/SHA256SUMS
```

The files contain inference parameters and public configuration. Original
optimizer states and private training-machine metadata were removed while
preserving tensor values. They load with `torch.load(..., weights_only=True)`.

The weights are available for non-commercial research and evaluation under
[their license](LICENSE). Third-party pretrained parameter rights retain
their original terms. The historical pretraining data are outside the indoor
dataset release.
