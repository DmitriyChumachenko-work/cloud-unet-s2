"""Build training patches from Sentinel-2 L2A COGs on AWS Open Data, labelled with the
Sen2Cor scene classification (SCL): classes 8, 9 (cloud medium/high probability) and
10 (thin cirrus) = cloud. These are *weak* labels: the network learns to imitate Sen2Cor,
so for a real benchmark evaluate on a hand-labelled set such as 38-Cloud or CloudSEN12."""
import os
import re

import numpy as np

ROOT = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs"
SCENE = re.compile(r"^S2[ABC]_(\d{1,2})([C-X])([A-Z]{2})_(\d{4})(\d{2})\d{2}_\d+_L2A$")
BANDS = ("B04", "B03", "B02", "B8A")   # red, green, blue, nir: same order as 38-Cloud
CLOUD_SCL = (8, 9, 10)
NODATA_SCL = (0, 1)


def band_url(scene_id, band, root=ROOT):
    m = SCENE.match(scene_id)
    if not m:
        raise ValueError(f"not a Sentinel-2 L2A COG scene id: {scene_id}")
    zone, lat_band, square, year, month = m.groups()
    return f"{root}/{int(zone)}/{lat_band}/{square}/{year}/{int(month)}/{scene_id}/{band}.tif"


def read_scene(scene_id, size=2048, offset=(0, 0), factor=1):
    """Window of ``size`` px at 20 m (or coarser with ``factor``) starting at ``offset`` (row, col).
    Returns x (4, H, W) reflectance, y (H, W) cloud 0/1, valid (H, W) 0/1."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    r0, c0 = offset
    out = (size // factor, size // factor)
    bands = []
    for b in BANDS:
        with rasterio.open(band_url(scene_id, b)) as s:
            k = 2 if s.res[0] < 15 else 1  # 10 m bands -> 20 m grid
            win = Window(c0 * k, r0 * k, size * k, size * k)
            bands.append(s.read(1, window=win, out_shape=out, resampling=Resampling.average))
    with rasterio.open(band_url(scene_id, "SCL")) as s:
        scl = s.read(1, window=Window(c0, r0, size, size), out_shape=out, resampling=Resampling.mode)
    x = np.stack(bands).astype("float32")
    x = np.clip((x - 1000) / 10000.0, 0, 1.5)  # L2A since baseline 04.00 has +1000 offset
    return x, np.isin(scl, CLOUD_SCL).astype("uint8"), (~np.isin(scl, NODATA_SCL)).astype("uint8")


def to_patches(x, y, valid, patch=128, min_valid=0.9):
    """Cut into non-overlapping patches, skipping those with too much no-data."""
    _, H, W = x.shape
    for r in range(0, H - patch + 1, patch):
        for c in range(0, W - patch + 1, patch):
            v = valid[r:r + patch, c:c + patch]
            if v.mean() >= min_valid:
                yield (r, c), x[:, r:r + patch, c:c + patch], y[r:r + patch, c:c + patch], v


def make_patches(scene_ids, out_dir, size=2048, patch=128, factor=1, reader=read_scene):
    os.makedirs(out_dir, exist_ok=True)
    stats = []
    for sid in scene_ids:
        x, y, v = reader(sid, size=size, factor=factor)
        n = 0
        for (r, c), px, py, pv in to_patches(x, y, v, patch):
            np.savez_compressed(os.path.join(out_dir, f"{sid}__{r:05d}_{c:05d}.npz"),
                                x=px.astype("float16"), y=py, valid=pv)
            n += 1
        stats.append((sid, n, float(y[v > 0].mean()) if v.any() else 0.0))
    return stats
