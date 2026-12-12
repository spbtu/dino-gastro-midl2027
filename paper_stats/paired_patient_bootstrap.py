"""Paired bootstrap on the patients, adapted (continued) vs generic.

For every backbone and for frozen / fine-tuned:
  - resample the 58 test patients with replacement B times
  - compute the macro F1 of generic and adapted on the same resample
  - delta = adapted - generic, 95% CI and two sided p-value
We do it for every seed and also for the mean of the 3 seeds (this is the one in the paper table).
The macro F1 is computed like sklearn (only classes that appear in y_true or y_pred).
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "predictions"
OUT = ROOT / "results"
B = 10000
RNG = np.random.default_rng(0)
NCLS = 23
SEEDS = ["iter1", "iter2", "iter3"]
ROOTS = {
    "DINOv2 ViT-S/14": ("dinov2_vits14_reg", "Complete_agreement_40_repro_unfrozen{}"),
    "DINO ViT-S/16": ("dino_vits16", "Complete_agreement_40_repro_dino_unfrozen{}"),
    "DINOv2 ViT-B/14": ("dinov2_vitb14_reg", "Complete_agreement_40_repro_vitb_unfrozen{}"),
}
STRAT = {"frozen": 0, "fine-tuned": 40}


def load(root, model, seed):
    df = pd.read_json(DATA / root / model / seed / "predict.json")
    df = df[(df.set_type == "Test") & df["Complete agreement"].notnull()]
    return df.sort_values("filename").reset_index(drop=True)


def patient_counts(df, patients):
    # TP, FP, FN for every patient and class, shape (num patients, 23)
    y = df["Complete agreement"].astype(int).to_numpy()
    p = df["PredictedClass"].astype(int).to_numpy()
    pid = df["num patient"].to_numpy()
    tp = np.zeros((len(patients), NCLS)); fp = tp.copy(); fn = tp.copy()
    idx = {q: i for i, q in enumerate(patients)}
    for yi, pi, qi in zip(y, p, pid):
        i = idx[qi]
        if yi == pi:
            tp[i, yi] += 1
        else:
            fp[i, pi] += 1; fn[i, yi] += 1
    return tp, fp, fn


def macro_f1(W, tp, fp, fn):
    TP, FP, FN = W @ tp, W @ fp, W @ fn
    present = (TP + FN + FP) > 0
    f1 = np.where(present, 2 * TP / np.maximum(2 * TP + FP + FN, 1e-12), 0.0)
    return 100 * f1.sum(1) / present.sum(1)


def summarize(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return d.mean(), lo, hi, max(p, 1.0 / (len(d) + 1))


rows = []
for exp, (stem, root_fmt) in ROOTS.items():
    for sname, unf in STRAT.items():
        root = root_fmt.format(unf)
        gen = [load(root, f"{stem}_generic", s) for s in SEEDS]
        con = [load(root, f"{stem}_continued", s) for s in SEEDS]
        for a, b in zip(gen, con):
            assert (a.filename.values == b.filename.values).all()
        patients = np.array(sorted(gen[0]["num patient"].unique()))
        # check that all seeds have the same images in the same order
        for a in gen + con:
            assert (a.filename.values == gen[0].filename.values).all()
        G = [patient_counts(d, patients) for d in gen]
        C = [patient_counts(d, patients) for d in con]
        W = RNG.multinomial(len(patients), np.ones(len(patients)) / len(patients), size=B).astype(float)
        W_full = np.ones((1, len(patients)))
        g_b = np.stack([macro_f1(W, *x) for x in G]); c_b = np.stack([macro_f1(W, *x) for x in C])
        g_pt = np.array([macro_f1(W_full, *x)[0] for x in G]); c_pt = np.array([macro_f1(W_full, *x)[0] for x in C])
        for k, s in enumerate(SEEDS):
            m, lo, hi, p = summarize(c_b[k] - g_b[k])
            rows.append(dict(experiment=exp, strategy=sname, level=s, generic=g_pt[k], adapted=c_pt[k],
                             delta=c_pt[k] - g_pt[k], ci_lo=lo, ci_hi=hi, p=p, n_patients=len(patients)))
        m, lo, hi, p = summarize((c_b - g_b).mean(0))
        rows.append(dict(experiment=exp, strategy=sname, level="mean of 3 seeds", generic=g_pt.mean(), adapted=c_pt.mean(),
                         delta=c_pt.mean() - g_pt.mean(), ci_lo=lo, ci_hi=hi, p=p, n_patients=len(patients)))

res = pd.DataFrame(rows)
OUT.mkdir(exist_ok=True)
res.to_csv(OUT / "paired_patient_bootstrap.csv", index=False)
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
