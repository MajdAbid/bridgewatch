"""Siamese U-Net change detector (FC-Siam-diff style) with the SSL4EO-S12 MoCo ResNet18 13-band Sentinel-2 encoder,
fine-tuned on OSCD (Daudt et al. 2018; 14 train / 10 test cities, L1C, 13 bands).
Usage: <venv>/bin/python track_model.py <oscd_dir> [random]   -> models/siam_oscd.pt (+ models/siam_oscd.json metrics)
'random' trains the same net from random init (ablation), saved as models/siam_oscd_random.*"""
import json, pathlib, sys, time
import numpy as np, tifffile, timm, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
OUT = pathlib.Path(__file__).parent / "models"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
CROP, ITERS, BATCH = 128, 4000, 16


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SiamUNet(nn.Module):
    def __init__(s, pretrained=False):
        super().__init__()
        s.enc = timm.create_model("resnet18", in_chans=13, features_only=True, pretrained=False)
        if pretrained:
            from torchgeo.models import ResNet18_Weights
            sd = ResNet18_Weights.SENTINEL2_ALL_MOCO.get_state_dict(progress=False)
            missing, _ = s.enc.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")}, strict=False)
            assert not missing, missing
        ch = s.enc.feature_info.channels()  # 64, 64, 128, 256, 512 at strides 2..32
        dec, c = [], ch[-1]
        for skip in reversed(ch[:-1]):
            dec.append(block(c + skip, skip)); c = skip
        s.dec = nn.ModuleList(dec)
        s.head = nn.Sequential(nn.Conv2d(c, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))

    def forward(s, a, b):  # a, b: (B,13,H,W) TOA reflectance (L1C / 1e4), H and W multiples of 32
        f = [(x - y).abs() for x, y in zip(s.enc(a), s.enc(b))]
        x = f[-1]
        for blk, skip in zip(s.dec, reversed(f[:-1])):
            x = blk(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear"), skip], 1))
        return F.interpolate(s.head(x), size=a.shape[-2:], mode="bilinear")


def load_model(path=OUT / "siam_oscd.pt"):
    ck = torch.load(path, map_location="cpu")
    m = SiamUNet()
    m.load_state_dict(ck["state"])
    m.thr = ck["thr"]
    return m


def city(root, name, labels):
    img = [np.stack([tifffile.imread(root / name / f"imgs_{t}_rect" / f"{b}.tif").astype("float32") for b in BANDS]) / 10000 for t in (1, 2)]
    y = np.asarray(Image.open(next((labels / name / "cm").glob("*cm.png"))).convert("L")) > 127
    h, w = min(i.shape[1] for i in img + [y[None]]), min(i.shape[2] for i in img + [y[None]])
    return img[0][:, :h, :w], img[1][:, :h, :w], y[:h, :w]


def batch(data, rng):
    a, b, y = [], [], []
    for _ in range(BATCH):
        i1, i2, m = data[rng.integers(len(data))]
        _, h, w = i1.shape
        r, c = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
        i1, i2, m = i1[:, r:r + CROP, c:c + CROP], i2[:, r:r + CROP, c:c + CROP], m[r:r + CROP, c:c + CROP]
        if rng.random() < 0.15:  # same scene twice under different radiometry -> must say "no change"
            i2, m = i1, np.zeros_like(m)
        if rng.random() < 0.5:
            i1, i2 = i2, i1
        k, flip = rng.integers(4), rng.random() < 0.5
        aug = lambda z: np.rot90(z[..., ::-1] if flip else z, k, (-2, -1))
        gain = lambda: rng.normal(1, 0.08, (13, 1, 1)) * rng.normal(1, 0.05) + rng.normal(0, 0.01, (13, 1, 1))  # season/atmosphere jitter
        a.append(aug(i1) * gain()); b.append(aug(i2) * gain()); y.append(aug(m))
    t = lambda z: torch.from_numpy(np.ascontiguousarray(np.stack(z), "float32")).to(DEV)
    return t(a), t(b), t(y)[:, None]


def predict(model, i1, i2):
    _, h, w = i1.shape
    ph, pw = -h % 32, -w % 32
    t = lambda z: F.pad(torch.from_numpy(z)[None], (0, pw, 0, ph), mode="reflect").to(DEV)
    with torch.no_grad():
        return torch.sigmoid(model(t(i1), t(i2)))[0, 0, :h, :w].cpu().numpy()


def scores(probs, ys, thr):
    tp = sum(((p > thr) & y).sum() for p, y in zip(probs, ys))
    fp = sum(((p > thr) & ~y).sum() for p, y in zip(probs, ys))
    fn = sum(((p <= thr) & y).sum() for p, y in zip(probs, ys))
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(f1=round(float(2 * pr * rc / max(pr + rc, 1e-9)), 4), precision=round(float(pr), 4), recall=round(float(rc), 4),
                iou=round(float(tp / max(tp + fp + fn, 1)), 4))


def main():
    root = pathlib.Path(sys.argv[1])
    pretrained = "random" not in sys.argv
    imgs = root / "Onera Satellite Change Detection dataset - Images"
    split = {s: open(imgs / f"{s}.txt").read().strip().split(",") for s in ("train", "test")}
    train = [city(imgs, c, root / "Onera Satellite Change Detection dataset - Train Labels") for c in split["train"]]
    test = [city(imgs, c, root / "Onera Satellite Change Detection dataset - Test Labels") for c in split["test"]]
    torch.manual_seed(0); rng = np.random.default_rng(0)
    model = SiamUNet(pretrained).to(DEV)
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": 1e-4 if pretrained else 3e-4},
                             {"params": list(model.dec.parameters()) + list(model.head.parameters()), "lr": 3e-4}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4 if pretrained else 3e-4, 3e-4], total_steps=ITERS)
    t0 = time.time()
    for it in range(ITERS):
        model.train()
        a, b, y = batch(train, rng)
        logit = model(a, b)
        p = torch.sigmoid(logit)
        loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(5.0, device=DEV)) \
            + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)  # BCE + soft Dice (change is ~5% of pixels)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 250 == 0:
            print(f"  it {it:5d}  loss {loss.item():.3f}  {time.time() - t0:.0f}s", flush=True)
    model.eval()
    ptr = [predict(model, a, b) for a, b, _ in train]
    thr = max(np.arange(0.1, 0.95, 0.05), key=lambda t: scores(ptr, [y for *_, y in train], t)["f1"])  # chosen on train only
    pte = [predict(model, a, b) for a, b, _ in test]
    res = dict(encoder="SSL4EO-S12 MoCo ResNet18" if pretrained else "random init", iters=ITERS, thr=round(float(thr), 2),
               train=scores(ptr, [y for *_, y in train], thr), test=scores(pte, [y for *_, y in test], thr),
               test_per_city={c: scores([p], [y], thr)["f1"] for c, p, (*_, y) in zip(split["test"], pte, test)})
    OUT.mkdir(exist_ok=True)
    tag = "siam_oscd" if pretrained else "siam_oscd_random"
    torch.save(dict(state=model.state_dict(), thr=float(thr)), OUT / f"{tag}.pt")
    json.dump(res, open(OUT / f"{tag}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
