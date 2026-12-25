# cloud-unet-s2

**Cloud masks for Sentinel-2 (and Landsat 8) with a compact PyTorch U-Net: from free data to a
trained model and a cloud-probability GeoTIFF in four commands.**

![Held-out Sentinel-2 scene near Astana, 17 June 2024](docs/demo_astana_2024-06-17.png)

*A scene the model never saw (tile 42UXB near Astana, 17 June 2024, whole tile). Left:
true colour. Middle: the Sen2Cor scene-classification clouds the model learned from. Right:
U-Net prediction, IoU 0.81 against Sen2Cor. A second held-out scene (tile 43UDR, 9 June 2024)
gives IoU 0.86 ([image](docs/demo_43UDR_2024-06-09.png)).*

## Which weights to use
**`weights/human_swir_40m.pt`** is trained on clouds drawn by people (CloudSEN12+) and has a fifth band,
SWIR (B11), where snow is dark and clouds are bright. The first model,
`weights/s2_scl_kz_40m.pt`, learned from Sen2Cor with four bands and calls almost all snow cloud:
do not use it in winter.

![Snow around Astana, 4 and 19 December and 4 March 2026](docs/winter_astana_2026.png)

*Tile 42UXB around Astana, 4 and 19 December 2026 and 4 March 2026. The new model leaves the snow alone.
The last row shows its weak side: part of the thin cloud over snow is missed. Nobody has labelled
these three scenes by hand.*

Agreement with human labels, IoU (1 = the same mask), cloud = thick + thin. None of these images was
used for training:

| Images | Number | First model | **New model** | Sen2Cor |
|---|---:|---:|---:|---:|
| CloudSEN12+ test part, world | 1046 | 0.45 | **0.76** | 0.60 |
| Kazakhstan | 131 | 0.46 | **0.70** | 0.73 |
| Kazakhstan without its one largest error | 130 | 0.41 | **0.84** | 0.68 |

| Marked as cloud, world test part | First model | **New model** | Sen2Cor |
|---|---:|---:|---:|
| thick cloud (higher is better) | 87% | **94%** | 83% |
| thin cloud (higher is better) | 56% | **68%** | 71% |
| cloud shadow (lower is better) | 48% | **27%** | 38% |
| clear ground and snow (lower is better) | 30% | **4%** | 11% |

- Kazakhstan has few images, so its figure is uncertain (95% interval 0.49-0.88). One large image of
  thin cloud, 16 February 2021, decides the difference with Sen2Cor.
- Without snow the first model does better in Kazakhstan: 0.76 against 0.70, for the same reason.
- Sen2Cor is the mask that comes with the Sentinel-2 product, mostly processing version 05.00.
- Both the labels and the band changed, so the table does not say how much each of them gives.

```bash
# bands red, green, blue, B8A, B11 at 40 m
cloudunet predict weights/human_swir_40m.pt scene.tif cloud_prob.tif --offset 0

# train it again (1 hour on 4 CPU cores, reads about 35 GB) and measure it
python scripts/cloudsen12.py patches cs12/
cloudunet train --patches cs12/train --val-patches cs12/validation --epochs 12 --lr 3e-3 --out runs/human
python scripts/cloudsen12.py score weights/human_swir_40m.pt
```
Trained on 10,839 patches of 128 px. Kazakhstan, Uzbekistan, Kyrgyzstan, Turkmenistan
and Tajikistan were kept out of the training. Log: [docs/train_history_human_swir.csv](docs/train_history_human_swir.csv).

## Quick start: the first model, labels from Sen2Cor
```bash
pip install "cloud-unet-s2 @ git+https://github.com/DmitriyChumachenko-work/cloud-unet-s2"

# 1. 992 training patches (128 px at 40 m) from 16 partly cloudy scenes over Kazakhstan
cloudunet make-s2 $(cat docs/train_scenes.txt) --factor 2 --out patches/

# 2. train (about 6 minutes on 4 CPU cores, seconds per epoch on a GPU)
cloudunet train --patches patches/ --epochs 12 --lr 3e-3 --out runs/s2

# 3. predict a 4-band GeoTIFF (red, green, blue, NIR; Sentinel-2 L2A digital numbers)
cloudunet predict runs/s2/best.pt scene_rgbn.tif cloud_prob.tif              # original ESA files since 2022
cloudunet predict runs/s2/best.pt scene_rgbn.tif cloud_prob.tif --offset 0   # AWS copies, older files
```
The trained weights from the run below are in `weights/s2_scl_kz_40m.pt`. They were trained at
40 m, so resample the input to about 40 m.

**Mind the offset.** ESA products since January 2022 store reflectance × 10000 + 1000. The AWS
copies usually have the 1000 removed already. `make-s2` reads this from the scene metadata;
`predict` takes `--offset` and warns when the values do not look like the chosen one.

## Results of the first model against Sen2Cor
| | Size | IoU | F1 | Accuracy |
|---|---:|---:|---:|---:|
| Validation (3 scenes held out by scene) | 170 patches | 0.802 | 0.890 | 0.940 |
| New scene, 42UXB, 2024-06-17 | whole tile | 0.805 | 0.892 | 0.896 |
| New scene, 43UDR, 2024-06-09 | whole tile | 0.857 | 0.923 | 0.933 |
| New scene, 42UXB, 2026-08-31 | whole tile | 0.925 | 0.961 | 0.963 |
| New scene, 42UXB, 2026-09-15 | whole tile | 0.849 | 0.918 | 0.934 |
| New scene, 42UXB, 2026-09-17 | whole tile | 0.778 | 0.875 | 0.892 |

The validation scenes also choose the best epoch, so the new scenes are the fairer test. Other
dates of tile 42UXB are in the training set. To repeat a row (add `--png` for the picture, needs
matplotlib):

```bash
python scripts/evaluate_scene.py weights/s2_scl_kz_40m.pt S2A_42UXB_20240617_0_L2A
```

**Fixed on 25 December 2026.** The first version subtracted the 1000 offset from AWS copies that no
longer had it, so dark pixels became zero, and on original ESA files the model marked almost
everything as cloud. The offset handling is corrected and the model is trained again on a new list
of scenes, so these figures replace the earlier ones and the validation row is not comparable.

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
scores of the first model measure agreement with Sen2Cor, not with a human. Against people it is much
weaker, see the tables at the top. Human labels are not perfect either: the edge of a thin cloud is a
matter of opinion.

## Development
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .[test] && pytest -q
```
Tests run offline in under a minute: model shapes, loss and metrics, patch cutting, a short
training run that must reach IoU > 0.8 on synthetic clouds, seam-free sliding-window
inference, the 38-Cloud reader, the reflectance offset and a five-band model.

MIT licence. Sentinel-2 data: Copernicus, ESA. Human labels:
[CloudSEN12+](https://huggingface.co/datasets/tacofoundation/cloudsen12), CC0,
[Aybar et al., 2024](https://doi.org/10.1016/j.dib.2024.110852).
