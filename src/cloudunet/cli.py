"""cloudunet: make Sentinel-2 patches, train a U-Net, evaluate and predict.

  cloudunet make-s2 S2A_42UXB_20240518_0_L2A ... --out patches/
  cloudunet train --patches patches/ --epochs 30 --out runs/s2
  cloudunet train --cloud38 /data/38-Cloud_training --epochs 30 --out runs/c38
  cloudunet predict runs/s2/best.pt scene.tif cloud_prob.tif
"""
import argparse
import glob
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cloudunet", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-s2", help="patches + SCL labels from Sentinel-2 on AWS")
    m.add_argument("scenes", nargs="+")
    m.add_argument("--out", default="patches")
    m.add_argument("--size", type=int, default=2048, help="window in 20 m px from the tile corner")
    m.add_argument("--patch", type=int, default=128)
    m.add_argument("--factor", type=int, default=1, help="downsample (2 = 40 m)")
    t = sub.add_parser("train")
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--patches", help="folder of .npz patches")
    src.add_argument("--cloud38", help="38-Cloud training root")
    t.add_argument("--val-patches", help="separate folder of validation patches; without it --val is split off")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--base", type=int, default=16, help="U-Net width (16 = ~1.9M params)")
    t.add_argument("--val", type=float, default=0.2)
    t.add_argument("--workers", type=int, default=0)
    t.add_argument("--out", default="runs/exp")
    p = sub.add_parser("predict", help="cloud probability for a GeoTIFF with bands R, G, B, NIR (B8A) and, for the SWIR model, B11")
    p.add_argument("checkpoint")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--tile", type=int, default=256)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--offset", type=float, default=-1000,
                   help="added to the digital numbers: -1000 for original ESA files since 2022 (default), "
                        "0 for the AWS copies and older files")
    a = ap.parse_args(argv)

    if a.cmd == "make-s2":
        from .sentinel2 import make_patches
        for sid, n, frac in make_patches(a.scenes, a.out, a.size, a.patch, a.factor):
            print(f"{sid}: {n} patches, cloud {frac:.0%}")
        return 0

    if a.cmd == "train":
        from .data import Cloud38, NpzPatches, split_files
        from .train import fit
        if a.patches:
            tr = glob.glob(os.path.join(a.patches, "*.npz"))
            if a.val_patches:
                va = glob.glob(os.path.join(a.val_patches, "*.npz"))
            else:
                tr, va = split_files(tr, a.val)
            train_ds, val_ds = NpzPatches(tr, train=True), NpzPatches(va)
        else:
            names = Cloud38(a.cloud38).names
            tr, va = split_files(names, a.val, group=lambda n: n.split("LC08")[-1][:30])
            train_ds, val_ds = Cloud38(a.cloud38, names=tr, train=True), Cloud38(a.cloud38, names=va)
        fit(train_ds, val_ds, a.out, a.epochs, a.batch, a.lr, a.base, in_ch=len(train_ds[0][0]), workers=a.workers)
        return 0

    if a.cmd == "predict":
        from .predict import predict_geotiff
        from .train import load
        prob = predict_geotiff(load(a.checkpoint), a.src, a.dst, offset=a.offset, tile=a.tile, overlap=a.overlap)
        print(f"cloud cover {float((prob > 0.5).mean()):.1%} -> {a.dst}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
