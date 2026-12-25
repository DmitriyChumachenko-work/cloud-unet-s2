"""Compare the model with the Sen2Cor cloud classes on a whole Sentinel-2 tile (AWS copy).

  python scripts/evaluate_scene.py weights/s2_scl_kz_40m.pt S2A_42UXB_20240617_0_L2A --png demo.png

The picture needs matplotlib."""
import argparse

import torch

from cloudunet.metrics import confusion, scores
from cloudunet.predict import predict_array
from cloudunet.sentinel2 import BANDS_SWIR, read_scene
from cloudunet.train import load


def picture(path, x, y, prob, iou):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    rgb = np.clip(x[:3, ::4, ::4] / 0.35, 0, 1).transpose(1, 2, 0) ** 0.8
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    titles = ("Sentinel-2 true colour", "Sen2Cor SCL clouds", f"U-Net clouds (IoU {iou:.2f})")
    for ax, title, mask, colour in zip(axes, titles, (None, y > 0, prob > 0.5), (None, (1, 0, 0.8), (0, 0.8, 1))):
        im = rgb.copy()
        if mask is not None:
            m = mask[::4, ::4]
            im[m] = 0.4 * im[m] + 0.6 * np.array(colour)
        ax.imshow(im)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("scene")
    p.add_argument("--png")
    a = p.parse_args()
    model = load(a.checkpoint)
    x, y, valid = read_scene(a.scene, size=5490, factor=2, names=BANDS_SWIR[:model.in_ch])
    prob = predict_array(model, x)
    logits = torch.logit(torch.from_numpy(prob).double(), eps=1e-9)
    s = scores(*confusion(logits, torch.from_numpy(y).double(), torch.from_numpy(valid).double()))
    print(a.scene, " ".join(f"{k} {v:.3f}" for k, v in s.items()))
    if a.png:
        picture(a.png, x, y, prob, s["iou"])


if __name__ == "__main__":
    main()
