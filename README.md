# cloud-unet-s2

**Cloud masks for Sentinel-2 (and Landsat 8) with a compact PyTorch U-Net: from free data to a
trained model and a cloud-probability GeoTIFF in four commands.**

![Held-out Sentinel-2 scene near Astana, 17 June 2024](docs/demo_astana_2024-06-17.png)

*A scene the model never saw (tile 42UXB near Astana, 17 June 2024, shown at 80 m). Left:
true colour. Middle: the Sen2Cor scene-classification clouds the model learned from. Right:
U-Net prediction, IoU 0.82 against Sen2Cor. A second held-out scene (tile 43UDR, 9 June 2024)
gives IoU 0.81 ([image](docs/demo_43UDR_2024-06-09.png)).*

## Quick start
```bash
pip install "cloud-unet-s2 @ git+https://github.com/DmitriyChumachenko-work/cloud-unet-s2"

# 1. 1,024 training patches (128 px at 40 m) from 16 partly cloudy scenes over Kazakhstan
cloudunet make-s2 S2A_42UXB_20240518_0_L2A S2B_42UXB_20240503_0_L2A S2B_44UMB_20240514_0_L2A \
  S2A_41UPQ_20240504_0_L2A S2A_43TFN_20240509_0_L2A ... --factor 2 --out patches/

# 2. train (about 5 minutes on a 4-core laptop CPU, seconds per epoch on a GPU)
cloudunet train --patches patches/ --epochs 12 --lr 3e-3 --out runs/s2

# 3. predict a 4-band GeoTIFF (red, green, blue, NIR; Sentinel-2 L2A digital numbers)
cloudunet predict runs/s2/best.pt scene_rgbn.tif cloud_prob.tif
```
The trained weights from the run below are in `weights/s2_scl_kz_40m.pt`.

## Results of the reference run
| | Patches | IoU | F1 | Accuracy |
|---|---:|---:|---:|---:|
| Validation (3 scenes held out by scene) | 192 | 0.907 | 0.951 | 0.967 |
| New scene, 42UXB, 2024-06-17 | 1024² px | 0.819 | 0.900 | 0.880 |
| New scene, 43UDR, 2024-06-09 | 1024² px | 0.805 | 0.892 | 0.888 |

U-Net with 1.96 M parameters (`--base 16`, 4 levels), BCE + Dice loss, AdamW with a one-cycle
schedule, random flips and 90° rotations. Per-epoch log: [docs/train_history_s2_scl_kz.csv](docs/train_history_s2_scl_kz.csv).

## How it works
- **Data straight from the cloud.** `make-s2` reads only the needed window of the Sentinel-2 L2A
  Cloud-Optimized GeoTIFFs on [AWS Open Data](https://registry.opendata.aws/sentinel-2-l2a-cogs/):
  bands B04, B03, B02, B8A resampled to one grid, and the SCL layer as the label
  (classes 8, 9, 10 = cloud; 0, 1 = no data and masked out of the loss).
- **Scene-wise split**, so patches of one scene never appear in both train and validation.
- **Seamless inference** on images of any size: overlapping tiles blended with a Hann window,
  so there are no tile seams in the mask.
- **38-Cloud support**: `cloudunet train --cloud38 /path/38-Cloud_training` trains on the public
  hand-labelled Landsat 8 dataset ([Mohajerani & Saeedi, 2019](https://github.com/SorourMo/38-Cloud-A-Cloud-Segmentation-Dataset))
  with the same band order.

## Be honest about the labels
Sen2Cor SCL is itself an algorithm, so on Sentinel-2 the model learns to *imitate Sen2Cor*
(and its habits: bright soil and snow can be called cloud, thin cloud edges are missed). The
scores above measure agreement with Sen2Cor, not with a human. For a real accuracy figure,
fine-tune and test on hand-labelled data such as 38-Cloud or
[CloudSEN12](https://cloudsen12.github.io/).

## Development
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .[test] && pytest -q
```
Tests run offline in under a minute: model shapes, loss and metrics, patch cutting, a short
training run that must reach IoU > 0.8 on synthetic clouds, seam-free sliding-window
inference and the 38-Cloud reader.

MIT licence. Sentinel-2 data: Copernicus, ESA.
