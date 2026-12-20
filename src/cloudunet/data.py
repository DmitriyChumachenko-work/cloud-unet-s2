"""Datasets: patches saved as .npz (from Sentinel-2) and the public 38-Cloud layout."""
import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset


def augment(x, y, v, rng):
    k = int(rng.integers(4))
    x, y, v = (np.rot90(a, k, axes=(-2, -1)) for a in (x, y, v))
    if rng.random() < 0.5:
        x, y, v = (a[..., ::-1] for a in (x, y, v))
    return (np.ascontiguousarray(a) for a in (x, y, v))


class NpzPatches(Dataset):
    """Folder of ``*.npz`` with ``x`` (bands, H, W) float reflectance 0..1, ``y`` (H, W) 0/1 and
    optional ``valid`` (H, W) 0/1."""

    def __init__(self, files, train=False, seed=0):
        self.files = sorted(files)
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        z = np.load(self.files[i])
        x = z["x"].astype("float32")
        y = z["y"].astype("float32")
        v = z["valid"].astype("float32") if "valid" in z else np.ones_like(y)
        if self.train:
            x, y, v = augment(x, y, v, self.rng)
        return torch.from_numpy(x), torch.from_numpy(y)[None], torch.from_numpy(v)[None]


class Cloud38(Dataset):
    """38-Cloud (Mohajerani & Saeedi, 2019; Landsat 8, 384x384 patches).
    Expects ``<root>/train_red/red_<name>.TIF`` ... ``train_nir``, ``train_gt/gt_<name>.TIF``.
    Digital numbers are scaled by 1/65535; all-zero pixels are no-data."""

    BANDS = ("red", "green", "blue", "nir")

    def __init__(self, root, split="train", names=None, train=False, seed=0):
        from PIL import Image  # noqa: F401  (TIFFs are 16-bit; read via rasterio below)
        self.root, self.split = root, split
        if names is None:
            names = [os.path.basename(p)[4:] for p in glob.glob(os.path.join(root, f"{split}_red", "red_*"))]
        self.names = sorted(names)
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.names)

    def _read(self, folder, prefix, name):
        import rasterio
        with rasterio.open(os.path.join(self.root, f"{self.split}_{folder}", f"{prefix}_{name}")) as s:
            return s.read(1)

    def __getitem__(self, i):
        n = self.names[i]
        x = np.stack([self._read(b, b, n) for b in self.BANDS]).astype("float32") / 65535.0
        y = (self._read("gt", "gt", n) > 0).astype("float32")
        v = (x.sum(0) > 0).astype("float32")
        if self.train:
            x, y, v = augment(x, y, v, self.rng)
        return torch.from_numpy(x), torch.from_numpy(y)[None], torch.from_numpy(v)[None]


def split_files(files, val_fraction=0.2, seed=0, group=lambda f: os.path.basename(f).split("__")[0]):
    """Split by scene (group) so patches of one scene never land in both sets."""
    groups = sorted({group(f) for f in files})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_fraction))) if len(groups) > 1 else 0
    val = set(groups[:n_val])
    return [f for f in files if group(f) not in val], [f for f in files if group(f) in val]
