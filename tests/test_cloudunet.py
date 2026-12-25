import glob

import numpy as np
import pytest
import torch

from cloudunet import UNet, confusion, dice_bce_loss, scores
from cloudunet.data import Cloud38, NpzPatches, split_files
from cloudunet.predict import predict_array, predict_geotiff
from cloudunet.sentinel2 import band_url, dn_offset, make_patches, to_patches, to_reflectance
from cloudunet.train import evaluate, fit, load


def test_unet_shapes_and_odd_sizes():
    m = UNet(in_ch=4, base=8, depth=3)
    assert m(torch.zeros(2, 4, 64, 64)).shape == (2, 1, 64, 64)
    assert m(torch.zeros(1, 4, 72, 40)).shape == (1, 1, 72, 40)


def test_loss_and_metrics():
    y = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    good, bad = (y * 20 - 10), (10 - y * 20)
    assert dice_bce_loss(good, y) < 0.05 < dice_bce_loss(bad, y)
    v = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    assert confusion(good, y, v) == (1, 0, 0, 1)
    s = scores(*confusion(bad, y))
    assert s["iou"] == 0 and s["accuracy"] == 0
    assert scores(8, 2, 2, 88)["f1"] == pytest.approx(0.8)


def test_band_url():
    assert band_url("S2B_42UXB_20240503_0_L2A", "SCL").endswith("/42/U/XB/2024/5/S2B_42UXB_20240503_0_L2A/SCL.tif")
    with pytest.raises(ValueError):
        band_url("nope", "B04")


def _fake_reader(sid, size=256, factor=1):
    rng = np.random.default_rng(len(sid))
    n = size // factor
    x = rng.random((4, n, n)).astype("float32") * 0.2
    y = np.zeros((n, n), "uint8")
    y[: n // 2] = 1
    x[:, : n // 2] += 0.6  # clouds are bright
    v = np.ones((n, n), "uint8")
    v[-8:] = 0  # some no-data at the bottom
    return x, y, v


def test_patches_and_dataset(tmp_path):
    stats = make_patches(["S2A_42UXB_20240518_0_L2A", "S2B_44UMB_20240514_0_L2A"], tmp_path,
                         size=128, patch=32, reader=_fake_reader)
    assert [s[1] for s in stats] == [12, 12]  # bottom row of patches dropped for no-data
    files = sorted(glob.glob(str(tmp_path / "*.npz")))
    tr, va = split_files(files, 0.5)
    assert len(tr) == len(va) == 12 and {f.split("__")[0] for f in tr}.isdisjoint({f.split("__")[0] for f in va})
    x, y, v = NpzPatches(tr, train=True)[0]
    assert x.shape == (4, 32, 32) and y.shape == v.shape == (1, 32, 32)


def test_to_patches_skips_nodata():
    x, y, v = _fake_reader("a", 64)
    assert len(list(to_patches(x, y, v, 32, min_valid=0.99))) == 2


def test_fit_learns_bright_clouds(tmp_path):
    make_patches(["S2A_42UXB_20240518_0_L2A", "S2B_44UMB_20240514_0_L2A", "S2A_41UPQ_20240504_0_L2A"],
                 tmp_path / "p", size=128, patch=32, reader=_fake_reader)
    files = sorted(glob.glob(str(tmp_path / "p" / "*.npz")))
    tr, va = split_files(files, 0.34)
    hist = fit(NpzPatches(tr, train=True), NpzPatches(va), tmp_path / "run", epochs=6, batch=8,
               lr=1e-2, base=8, log=lambda *_: None)
    assert hist[-1]["val_iou"] > 0.8
    model = load(tmp_path / "run" / "best.pt")
    assert evaluate(model, torch.utils.data.DataLoader(NpzPatches(va), batch_size=8))["iou"] > 0.8


class _Mean(torch.nn.Module):
    in_ch = 4

    def forward(self, x):
        return (x.mean(1, keepdim=True) - 0.5) * 50


def test_sliding_window_matches_full_image():
    rng = np.random.default_rng(1)
    x = rng.random((4, 150, 210)).astype("float32")
    prob = predict_array(_Mean(), x, tile=64, overlap=16)
    full = torch.sigmoid(_Mean()(torch.from_numpy(x)[None]))[0, 0].numpy()
    assert prob.shape == (150, 210) and np.allclose(prob, full, atol=1e-4)


def test_cloud38_reader(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    name = "patch_1_1_by_1_LC08_L1TP_032029_20160420_20170223_01_T1.TIF"
    prof = dict(driver="GTiff", width=16, height=16, count=1, dtype="uint16", transform=from_origin(0, 16, 1, 1))
    for b in ("red", "green", "blue", "nir", "gt"):
        (tmp_path / f"train_{b}").mkdir()
        with rasterio.open(tmp_path / f"train_{b}" / f"{b}_{name}", "w", **prof) as d:
            a = np.full((16, 16), 255 if b == "gt" else 30000, "uint16")
            a[0, 0] = 0
            d.write(a, 1)
    ds = Cloud38(tmp_path)
    x, y, v = ds[0]
    assert len(ds) == 1 and x.shape == (4, 16, 16) and float(y.mean()) == pytest.approx(255 / 256)
    assert float(v[0, 0, 0]) == 0 and float(x[0, 1, 1]) == pytest.approx(30000 / 65535)


def test_offset_follows_scene_metadata():
    assert dn_offset({"s2:processing_baseline": "05.10", "earthsearch:boa_offset_applied": True}) == 0
    assert dn_offset({"s2:processing_baseline": "05.10", "earthsearch:boa_offset_applied": False}) == -1000
    assert dn_offset({"s2:processing_baseline": "05.10"}) == -1000
    assert dn_offset({"s2:processing_baseline": "03.01"}) == 0


def test_dark_pixels_survive_and_nodata_stays_zero():
    x = to_reflectance(np.array([0, 300, 5000], "uint16"), 0)
    assert np.allclose(x, [0, 0.03, 0.5])
    assert np.allclose(to_reflectance(np.array([0, 1300, 6000], "uint16"), -1000), x)


def test_esa_file_and_aws_copy_give_the_same_mask(tmp_path):
    import warnings

    import rasterio
    from rasterio.transform import from_origin
    aws = np.random.default_rng(2).integers(100, 9000, (4, 64, 64)).astype("uint16")
    prof = dict(driver="GTiff", width=64, height=64, count=4, dtype="uint16", crs="EPSG:32642",
                transform=from_origin(5e5, 5e6, 40, 40))
    for name, dn in (("aws", aws), ("esa", aws + 1000)):
        with rasterio.open(tmp_path / f"{name}.tif", "w", **prof) as d:
            d.write(dn)
    out = tmp_path / "out.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = predict_geotiff(_Mean(), tmp_path / "aws.tif", out, offset=0, tile=64, overlap=16)
        b = predict_geotiff(_Mean(), tmp_path / "esa.tif", out, offset=-1000, tile=64, overlap=16)
    assert np.allclose(a, b, atol=1e-5)
    with pytest.warns(UserWarning, match="offset 0"):
        predict_geotiff(_Mean(), tmp_path / "aws.tif", out, offset=-1000, tile=64, overlap=16)
    with pytest.warns(UserWarning, match="offset -1000"):
        predict_geotiff(_Mean(), tmp_path / "esa.tif", out, offset=0, tile=64, overlap=16)


def test_five_band_model_is_trained_from_patches_and_checks_the_file(tmp_path):
    import rasterio
    from cloudunet.cli import main
    from cloudunet.train import load
    rng = np.random.default_rng(0)
    for part, n in (("train", 6), ("val", 2)):
        (tmp_path / part).mkdir()
        for i in range(n):
            y = np.zeros((32, 32), "uint8")
            y[:, 16:] = 1
            np.savez(tmp_path / part / f"s{i}__0.npz", x=(rng.random((5, 32, 32)) * 0.1 + y * 0.5).astype("float16"), y=y)
    main(["train", "--patches", str(tmp_path / "train"), "--val-patches", str(tmp_path / "val"), "--epochs", "1",
          "--batch", "2", "--base", "4", "--out", str(tmp_path / "run")])
    model = load(tmp_path / "run" / "best.pt")
    assert model.in_ch == 5
    for bands in (4, 5):
        with rasterio.open(tmp_path / f"{bands}.tif", "w", driver="GTiff", width=32, height=32, count=bands,
                           dtype="uint16") as d:
            d.write(rng.integers(100, 9000, (bands, 32, 32)).astype("uint16"))
    assert predict_geotiff(model, tmp_path / "5.tif", tmp_path / "out.tif", offset=0, tile=32, overlap=8).shape == (32, 32)
    with pytest.raises(ValueError, match="5 bands"):
        predict_geotiff(model, tmp_path / "4.tif", tmp_path / "out.tif", offset=0, tile=32, overlap=8)
