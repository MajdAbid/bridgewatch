"""Per-year activity model: P(construction active at this bridge in year t), t = 2016..2026. Gives the operating answers
"did work start, when, is it still going" in one output. Same bridges, folds and subgroups as site_model.py.
Targets (masked where unknown):
  web-dated construction    active from start to end year (end unknown: start and start+1 active, later years masked)
  NBI new, no web dates     year built and the year before active; years <= built-5 inactive (long bridges take 2-4 years)
                            and years >= built+2 inactive (finished: the new deck stays, the activity stops); rest masked
  other construction        only "some year active" is known: trained through the max over years
  no construction           every year inactive
Inputs per year: Siamese-encoder S2 features, change vs previous year and vs 2016; AlphaEarth (2017-2025, edge years copied);
radar s1 (s1_annual.py) if present; NAIP change stats + tracker summaries broadcast to every year.
Model: per-year MLP -> bidirectional GRU over the 11 years -> per-year logit.
Outputs: site score = max_t P; onset = first year with P >= 0.5 (else argmax); finish = last such year.
Writes labels/onset_eval.json, labels/onset_oof.npz (out-of-fold per-year probabilities, repeat 0) and labels/activity.csv:
every site (labelled bridges: out-of-fold mean over repeats; uncertain bridges, the 30 projects and data centers: mean of
5 models fitted on every labelled bridge) with p2016..p2026, score, onset, finish and an operating status:
  active now        P(2026) >= 0.5 and work first seen before 2025
  started recently  P(2026) >= 0.5 and first seen in 2025 or 2026
  completed         some year >= 0.5, 2026 below
  quiet             no year reaches 0.5
Usage: <venv>/bin/python onset_model.py [--no-s1]"""
import csv, json, sys
import numpy as np, torch, torch.nn as nn
from fetch_naip import ROOT
from site_model import auc, data, folds, REPEATS
from experiments import prec_at_rec, rec_at_prec

EPOCHS, YEARS = 300, np.arange(2016, 2027)
L = ROOT.parent / "labels"
torch.set_num_threads(6)


def targets(F, y):
    lab = {r["site"]: r for r in csv.DictReader(open(L / "bridge_labels.csv"))}
    T, M = np.zeros((len(y), 11), "float32"), np.zeros((len(y), 11), "float32")
    for i, s in enumerate(F["site"]):
        if y[i] == 0:
            M[i] = 1; continue
        r = lab[s]; st, en = r["start"][:4], r["end"][:4]
        if st.isdigit():
            a, b = int(st), int(en) if en.isdigit() else None
            for j, t in enumerate(YEARS):
                if t < a: M[i, j] = 1
                elif b is not None and t <= b: T[i, j] = M[i, j] = 1
                elif b is None and t <= a + 1: T[i, j] = M[i, j] = 1
                elif b is not None: M[i, j] = 1  # after the reported end: inactive
        elif r["nbi_cls"] == "new" and r["year_built"].isdigit():
            yb = int(r["year_built"])
            for j, t in enumerate(YEARS):
                if yb - 1 <= t <= yb: T[i, j] = M[i, j] = 1
                elif t <= yb - 5 or t >= yb + 2: M[i, j] = 1
    return T, M


def inputs(F, use_s1):
    s2 = F["s2"]                                                   # (n, 11, 768)
    ae = np.concatenate([F["ae"][:, :1], F["ae"], F["ae"][:, -1:]], 1)  # 2017-2025 -> 2016-2026
    seq = [s2, np.diff(s2, axis=1, prepend=s2[:, :1]), s2 - s2[:, :1], ae, np.diff(ae, axis=1, prepend=ae[:, :1])]
    if use_s1:
        s1 = F["s1"]; seq += [s1, np.diff(s1, axis=1, prepend=s1[:, :1]), s1 - s1[:, :1]]
    st = np.concatenate([F["trk"], F["naip"]], 1)
    return np.concatenate(seq + [np.repeat(st[:, None], 11, 1)], 2).astype("float32")


class Net(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Dropout(0.3))
        s.gru = nn.GRU(64, 32, batch_first=True, bidirectional=True)
        s.out = nn.Linear(64, 1)

    def forward(s, x):
        return s.out(s.gru(s.inp(x))[0])[..., 0]


def fit_predict(X, T, M, y, tr, te, seed):
    torch.manual_seed(seed)
    mu, sd = X[tr].mean((0, 1)), X[tr].std((0, 1)) + 1e-6
    x = torch.tensor((X - mu) / sd)
    t, m, yy = torch.tensor(T), torch.tensor(M), torch.tensor(y, dtype=torch.float32)
    net = Net(X.shape[2]); opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    w = (1 - y[tr].mean()) / y[tr].mean()
    for _ in range(EPOCHS):
        net.train(); opt.zero_grad()
        z = net(x[tr])
        per_year = (nn.functional.binary_cross_entropy_with_logits(z, t[tr], reduction="none") * m[tr]).sum() / m[tr].sum()
        site = nn.functional.binary_cross_entropy_with_logits(z.max(1).values, yy[tr], pos_weight=torch.tensor(w))
        (per_year + site).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(x[te])).numpy()


def onset_finish(P):
    act = P >= 0.5
    on = np.where(act.any(1), act.argmax(1), np.diff(P, axis=1, prepend=0).argmax(1))
    fin = np.where(act.any(1), 10 - act[:, ::-1].argmax(1), P.argmax(1))
    return YEARS[on], YEARS[fin]


def main():
    use_s1 = "--no-s1" not in sys.argv
    D, ok, F, y, groups, _ = data()
    T, M = targets(F, y)
    X = inputs(F, use_s1)
    lab = {r["site"]: r for r in csv.DictReader(open(L / "bridge_labels.csv"))}
    rule = {r["site"]: r["main_onset_year"] for r in json.load(open(L / "dashboard" / "sites.json"))}
    Psum = np.zeros((len(y), 11))
    res, ops, P0 = {g: [] for g in groups}, {"prec@80rec_all": [], "prec@80rec_tristate": [], "rec@90prec_all": []}, None
    on_hit, fin_hit = [], []
    st = np.array([int(lab[s]["start"][:4]) if lab[s]["start"][:4].isdigit() and y[i] else 0 for i, s in enumerate(F["site"])])
    en = np.array([int(lab[s]["end"][:4]) if lab[s]["end"][:4].isdigit() and y[i] else 0 for i, s in enumerate(F["site"])])
    for rep in range(REPEATS):
        P = np.zeros((len(y), 11))
        for te in folds(F, np.random.default_rng(rep)):
            P[te] = fit_predict(X, T, M, y, np.where(~te)[0], np.where(te)[0], rep)
        s = P.max(1); Psum += P / REPEATS
        for g, sel in groups.items():
            res[g].append(auc(s[sel], y[sel]))
        h = groups["NY NJ CT PA"]
        ops["prec@80rec_all"].append(prec_at_rec(s, y)); ops["prec@80rec_tristate"].append(prec_at_rec(s[h], y[h])); ops["rec@90prec_all"].append(rec_at_prec(s, y))
        on, fin = onset_finish(P)
        on_hit.append(np.mean(np.abs(on - st)[st > 0] <= 1)); fin_hit.append(np.mean(np.abs(fin - en)[en > 0] <= 1))
        if rep == 0:
            P0 = P
        print("repeat", rep, round(res["all"][-1], 3), "onset<=1y", round(on_hit[-1], 3), "finish<=1y", round(fin_hit[-1], 3), flush=True)
    dated = [i for i, s in enumerate(F["site"]) if st[i] > 0 and rule.get(s)]
    m = lambda v: dict(mean=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3))
    on0, _ = onset_finish(P0)
    out = dict(inputs="s2+ae+trk+naip" + ("+s1" if use_s1 else ""), auc={g: m(v) for g, v in res.items()}, ops={k: m(v) for k, v in ops.items()},
               onset_within_1y=m(on_hit), finish_within_1y=m(fin_hit), n_onset=int((st > 0).sum()), n_finish=int((en > 0).sum()),
               same_sites_as_rule=dict(n=len(dated), model=round(float(np.mean([abs(on0[i] - st[i]) <= 1 for i in dated])), 3),
                                       rule=round(float(np.mean([abs(rule[F["site"][i]] - st[i]) <= 1 for i in dated])), 3)))
    tag = "onset" + ("" if use_s1 else "_nos1")
    json.dump(out, open(L / f"{tag}_eval.json", "w"), indent=1)
    np.savez_compressed(L / f"{tag}_oof.npz", P=P0, site=F["site"], y=y)
    print(json.dumps(out, indent=1))
    # every other site: models fitted on all labelled bridges
    Xa, rest = inputs(D, use_s1), np.where(~ok)[0]
    Ta, Ma = np.zeros((len(ok), 11), "float32"), np.zeros((len(ok), 11), "float32")
    Ta[ok], Ma[ok] = T, M
    ya = np.zeros(len(ok), int); ya[ok] = y
    Pr = np.mean([fit_predict(Xa, Ta, Ma, ya, np.where(ok)[0], rest, seed) for seed in range(5)], 0)
    Pall = np.zeros((len(ok), 11)); Pall[ok], Pall[rest] = Psum, Pr
    on, fin = onset_finish(Pall)
    with open(L / "activity.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["site", "kind"] + [f"p{t}" for t in YEARS] + ["score", "onset", "finish", "status"])
        for i, site in enumerate(D["site"]):
            p = Pall[i]
            st_ = ("started recently" if on[i] >= 2025 else "active now") if p[-1] >= 0.5 else "completed" if p.max() >= 0.5 else "quiet"
            w.writerow([site, "out_of_fold" if ok[i] else "full_model"] + [round(float(v), 3) for v in p]
                       + [round(float(p.max()), 3), int(on[i]) if p.max() >= 0.5 else "", int(fin[i]) if p.max() >= 0.5 else "", st_])


if __name__ == "__main__":
    main()
