"""Sliding-window inference on a large image with overlap blending."""
import numpy as np
import torch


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


def predict_geotiff(model, src_path, dst_path, scale=1 / 10000.0, offset=-1000, **kw):
    """4-band GeoTIFF (red, green, blue, nir) -> single-band uint8 cloud probability (0-100)."""
    import rasterio
    with rasterio.open(src_path) as s:
        x = (s.read().astype("float32") + offset) * scale
        prof = s.profile
    prob = predict_array(model, np.clip(x, 0, 1.5), **kw)
    prof.update(count=1, dtype="uint8", nodata=255, compress="deflate")
    with rasterio.open(dst_path, "w", **prof) as d:
        d.write((prob * 100).round().astype("uint8"), 1)
    return prob
