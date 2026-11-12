"""High-resolution change features from the earliest vs latest NAIP aerial photo of each site (0.6-1 m, from track_data.py).
Backbone: DINOv2 ViT-S/14 (self-supervised, frozen; timm vit_small_patch14_dinov2.lvd142m) on 448 px inputs -> 32x32 patch tokens.
Per site, for the 400 m box (centre 320 of 1024 px) and the whole 1.28 km square:
  emb      (2, 384)   CLS embedding of the box, before / after
  stats    (10,)      patch-token cosine distance after vs before: box mean, p50, p90, p99, share > 0.4; same five for the square
  gap      years between the two photos;  years (2,)
Writes bridges/naip_feats.npz (rows = sites with two photos). Usage: <venv>/bin/python naip_features.py"""
import numpy as np, timm, torch
from PIL import Image
from fetch_naip import ROOT

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
S = 448
MEAN, STD = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def load(f, box):
    im = Image.open(f).convert("RGB")
    if box:
        im = im.crop((352, 352, 672, 672))
    return (torch.from_numpy(np.asarray(im.resize((S, S), Image.BILINEAR))).permute(2, 0, 1).float() / 255 - MEAN) / STD


def stats(a, b):  # patch tokens (n, d) -> cosine-distance summary
    d = 1 - torch.nn.functional.cosine_similarity(a, b, dim=-1).cpu().numpy()
    return [d.mean(), np.median(d), np.percentile(d, 90), np.percentile(d, 99), (d > 0.4).mean()]


def main():
    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=S).to(DEV).eval()
    sites, EMB, ST, GAP, YRS = [], [], [], [], []
    for d in sorted(ROOT.glob("*/track")):
        f = sorted(d.glob("naip_*.png"))
        if len(f) != 2:
            continue
        x = torch.stack([load(f[0], True), load(f[1], True), load(f[0], False), load(f[1], False)]).to(DEV)
        with torch.no_grad():
            t = m.forward_features(x)  # (4, 1 + 1024, 384)
        EMB.append(t[:2, 0].cpu().numpy())
        ST.append(stats(t[0, 1:], t[1, 1:]) + stats(t[2, 1:], t[3, 1:]))
        y = [int(g.stem[5:9]) for g in f]
        sites.append(d.parent.name); GAP.append(y[1] - y[0]); YRS.append(y)
    np.savez_compressed(ROOT / "naip_feats.npz", site=np.array(sites), emb=np.array(EMB, "float32"), stats=np.array(ST, "float32"),
                        gap=np.array(GAP), years=np.array(YRS))
    print(len(sites), "sites")


if __name__ == "__main__":
    main()
