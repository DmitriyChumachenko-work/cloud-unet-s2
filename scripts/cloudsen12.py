"""Human-labelled CloudSEN12+ (Aybar et al., 2024, CC0) for training and testing at 40 m.

  python scripts/cloudsen12.py patches cs12/                    # cs12/train and cs12/validation
  cloudunet train --patches cs12/train --val-patches cs12/validation --epochs 12 --lr 3e-3 --out runs/human
  python scripts/cloudsen12.py score weights/human_swir_40m.pt  # test part and Kazakhstan

Only the expert-labelled ("high") images are read, by range requests, not the whole 111 GB: about
35 GB for ``patches`` and 5 GB for ``score``. Kazakhstan and its neighbours are kept out of the
training patches, so ``score`` can measure them. Needs: pip install pandas pyarrow requests"""
import argparse
import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from rasterio.io import MemoryFile

from cloudunet.metrics import scores
from cloudunet.predict import predict_array
from cloudunet.sentinel2 import to_reflectance

URL = "https://huggingface.co/datasets/tacofoundation/cloudsen12/resolve/main/cloudsen12-l2a.{:04d}.part.taco"
PARTS = 6
BANDS = (4, 3, 2, 9, 11)  # red, green, blue, B8A, B11 in the L2A files; the +1000 offset is already removed
HELD_OUT = ("Kazakhstan", "Uzbekistan", "Kyrgyzstan", "Turkmenistan", "Tajikistan")
CLASSES = ("clear", "thick cloud", "thin cloud", "shadow")
local = threading.local()


def read_range(part, start, length):
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(5):
        try:
            r = local.session.get(URL.format(part), headers={"Range": f"bytes={start}-{start + length - 1}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == length:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    raise OSError(f"part {part}: range {start}+{length} not read")


def footer(head):
    """Offset and length of the table of contents in a TACO or TORTILLA header."""
    return int.from_bytes(head[2:10], "little"), int.from_bytes(head[10:18], "little")


def catalogue():
    tables = []
    for part in range(PARTS):
        start, length = footer(read_range(part, 0, 50))
        tables.append(pd.read_parquet(io.BytesIO(read_range(part, start, length))).assign(part=part))
    t = pd.concat(tables, ignore_index=True)
    t = t[t.label_type == "high"].copy()
    t["test"] = (t["tortilla:data_split"] == "test") | t["rai:admin0"].isin(HELD_OUT)
    return t


def blocks(a, k=4):
    h, w = a.shape[-2] // k, a.shape[-1] // k
    return a.reshape(*a.shape[:-2], h, k, w, k)


def read_image(row):
    """Reflectance (5, H, W), majority class (H, W), cloud 0/1 and valid 0/1 on the 40 m grid."""
    raw = read_range(row["part"], int(row["tortilla:offset"]), int(row["tortilla:length"]))
    start, length = footer(raw)
    items = pq.read_table(io.BytesIO(raw[start:start + length])).to_pandas().set_index("tortilla:id")
    files = {k: raw[int(v["tortilla:offset"]):][:int(v["tortilla:length"])] for k, v in items.iterrows()}
    n = int(row["real_proj_shape"]) // 4 * 4  # the rest is padding
    with MemoryFile(files["s2l2a"]) as f, f.open() as s:
        dn = blocks(s.read(BANDS)[:, :n, :n])
    with MemoryFile(files["target"]) as f, f.open() as s:
        label = blocks(s.read(1)[:n, :n])
    share = np.stack([(label == k).sum((-3, -1)) for k in range(4)])
    x = to_reflectance(dn.astype("float32").mean((-3, -1)), 0)
    return x, share.argmax(0), (share[1] + share[2] >= 8).astype("uint8"), (dn > 0).all((-3, -1)).all(0).astype("uint8")


def cut(x, y, valid, seed, patch=128):
    """A 509 px image gives one padded patch, a 2000 px image four, one at random in each quarter."""
    size = y.shape[0]
    if size < patch:
        pad = ((0, patch - size),) * 2
        return [(np.pad(x, ((0, 0),) + pad), np.pad(y, pad), np.pad(valid, pad))]
    rng, out = np.random.default_rng(seed), []
    for top in (0, size // 2):
        for left in (0, size // 2):
            r, c = (k + int(rng.integers(0, size // 2 - patch + 1)) for k in (top, left))
            w = (slice(r, r + patch), slice(c, c + patch))
            out.append((x[(slice(None),) + w], y[w], valid[w]))
    return out


def save_patches(t, out, workers):
    t = t[~t.test & ~t.roi_id.isin(t[t.test].roi_id)]

    def one(args):
        seed, (_, row) = args
        x, _, y, valid = read_image(row)
        for i, (px, py, pv) in enumerate(cut(x, y, valid, seed)):
            if pv.mean() >= 0.5:
                name = f"{row['tortilla:id']}_{row['real_proj_shape']}__{i}.npz"
                np.savez(os.path.join(out, row["tortilla:data_split"], name), x=px.astype("float16"), y=py, valid=pv)

    for split in ("train", "validation"):
        os.makedirs(os.path.join(out, split), exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(one, enumerate(t.iterrows())), 1):
            if i % 500 == 0:
                print(f"{i} of {len(t)} images", flush=True)


def score(t, checkpoint, workers):
    from cloudunet.train import load
    model = load(checkpoint)
    bands = model.in_ch
    t = t[t.test]
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for (_, row), (x, label, y, valid) in zip(t.iterrows(), pool.map(read_image, (r for _, r in t.iterrows()))):
            small = y.shape[0] < 200
            p = predict_array(model, x[:bands], tile=128 if small else 256, overlap=32 if small else 64) > 0.5
            y, v = y > 0, valid > 0
            r = {"country": row["rai:admin0"], "split": row["tortilla:data_split"], "tp": (p & y & v).sum(),
                 "fp": (p & ~y & v).sum(), "fn": (~p & y & v).sum(), "tn": (~p & ~y & v).sum()}
            for k, name in enumerate(CLASSES):
                r[name], r[name + " marked"] = ((label == k) & v).sum(), ((label == k) & v & p).sum()
            rows.append(r)
    r = pd.DataFrame(rows)
    for title, part in (("test part, world", r[r.split == "test"]), ("Kazakhstan", r[r.country == "Kazakhstan"])):
        s = part.sum(numeric_only=True)
        print(f"{title}: {len(part)} images", " ".join(f"{k} {v:.3f}" for k, v in scores(s.tp, s.fp, s.fn, s.tn).items()))
        print("   marked as cloud:", ", ".join(f"{s[c + ' marked'] / max(s[c], 1):.1%} of {c}" for c in CLASSES))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("patches", "score"))
    p.add_argument("path", help="output folder for patches, model file for score")
    p.add_argument("--limit", type=int, help="only this many random images, for a trial")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    t = catalogue()
    if a.limit:
        t = t[t.test == (a.command == "score")].sample(a.limit, random_state=0)
    (save_patches if a.command == "patches" else score)(t, a.path, a.workers)


if __name__ == "__main__":
    main()
