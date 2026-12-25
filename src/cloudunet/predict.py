"""Sliding-window inference on a large image with overlap blending."""
import warnings

import numpy as np
import torch

from .sentinel2 import BANDS_SWIR, to_reflectance


def _weights(tile):
    r = np.hanning(tile + 2)[1:-1]
    return np.outer(r, r).astype("float32") + 1e-3


@torch.no_grad()
def predict_array(model, x, tile=256, overlap=64, device="cpu", batch=8):
    """x: (bands, H, W) float -> cloud probability (H, W). Edges are padded by reflection."""
    model.eval()
    C, H, W = x.shape
    step = tile - overlap
    ph = max(tile, -(-(H - tile) // step) * step + tile) if H > tile else tile
    pw = max(tile, -(-(W - tile) // step) * step + tile) if W > tile else tile
    xp = np.pad(x, ((0, 0), (0, ph - H), (0, pw - W)), mode="reflect" if min(H, W) > 1 else "edge")
    acc = np.zeros((ph, pw), "float32")
    wsum = np.zeros((ph, pw), "float32")
    w = _weights(tile)
    coords = [(r, c) for r in range(0, ph - tile + 1, step) for c in range(0, pw - tile + 1, step)]
    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        xb = torch.from_numpy(np.stack([xp[:, r:r + tile, c:c + tile] for r, c in chunk])).float().to(device)
        prob = torch.sigmoid(model(xb))[:, 0].cpu().numpy()
        for (r, c), p in zip(chunk, prob):
            acc[r:r + tile, c:c + tile] += p * w
            wsum[r:r + tile, c:c + tile] += w
    return (acc / wsum)[:H, :W]


def check_offset(dn, offset):
    """Warn when the digital numbers do not look like the chosen offset."""
    valid = dn[dn > 0]
    if not valid.size:
        return
    dark = float((valid < 1000).mean())
    if offset == -1000 and dark > 0.01:
        warnings.warn(f"{dark:.0%} of the values are below 1000, so the +1000 offset seems to be removed "
                      "already (as in the AWS copies): use offset 0")
    elif offset == 0 and dark == 0:
        warnings.warn("no values below 1000: if this is an original ESA product since January 2022, "
                      "use offset -1000")


def predict_geotiff(model, src_path, dst_path, offset=-1000, **kw):
    """Sentinel-2 L2A GeoTIFF with the bands of the model -> uint8 cloud probability (0-100).

    Bands: red, green, blue, nir (B8A) and, for a five-band model, SWIR (B11).
    ``offset`` is added to the digital numbers: -1000 for original ESA products since January 2022,
    0 for older products and for the AWS copies, where it is already removed."""
    import rasterio
    bands = model.in_ch
    with rasterio.open(src_path) as s:
        if s.count != bands:
            raise ValueError(f"the model needs {bands} bands ({', '.join(BANDS_SWIR[:bands])}), {src_path} has {s.count}")
        dn = s.read()
        prof = s.profile
    check_offset(dn, offset)
    prob = predict_array(model, to_reflectance(dn, offset), **kw)
    prof.update(count=1, dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(dst_path, "w", **prof) as d:
        d.write((prob * 100).round().astype("uint8"), 1)
    return prob
