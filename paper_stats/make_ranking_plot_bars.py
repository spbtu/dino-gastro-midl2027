"""Bar plot with the ranking of all 30 models (24 from the benchmark + our 3 pairs), frozen and fine-tuned."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = ROOT + "/results/benchmark/frozen_vs_finetuned_summary.csv"
# (frozen, fine-tuned) values from Table 3
OURS = {("DINOv2 ViT-S/14", "generic"): (75.14, 80.73), ("DINOv2 ViT-S/14", "adapted"): (79.00, 86.16),
        ("DINO ViT-S/16", "generic"): (77.05, 76.84), ("DINO ViT-S/16", "adapted"): (80.98, 86.69),
        ("DINOv2 ViT-B/14", "generic"): (74.97, 81.00), ("DINOv2 ViT-B/14", "adapted"): (79.22, 86.62)}
NAMES = {"convnext": "ConvNeXt-", "resnet": "ResNet-", "vgg": "VGG-"}
SIZE = {"tiny": "Tiny", "small": "Small", "base": "Base", "large": "Large"}

def pretty(m):
    fam, _, rest = m.partition("_")
    if fam == "convnext": return "ConvNeXt-" + SIZE[rest]
    if fam in ("dino", "dinov2"):
        arch = rest[3:]  # remove "vit"
        return f"{'DINO' if fam == 'dino' else 'DINOv2'} ViT-{arch[0].upper()}/{arch[1:]}"
    if fam == "vit":
        s, p = rest.split("_"); return f"ViT-{s.upper()}/{p}"
    for k in ("resnet", "vgg"):
        if m.startswith(k): return NAMES[k] + m[len(k):]
    raise ValueError(m)

ref = list(csv.DictReader(open(REF)))
assert len(ref) == 24
STYLE = {"reference": ("#c3c7ca", "o", 4), "generic": ("#D55E00", "s", 5), "adapted": ("#0072B2", "D", 5)}
fig, axes = plt.subplots(1, 2, figsize=(6.4, 6.6))
for i, (ax, col, title) in enumerate(zip(axes, ["frozen_mean", "finetuned_mean"], ["Frozen", "Fine-tuned"])):
    rows = [(float(r[col]), pretty(r["model"]), "reference") for r in ref]
    rows += [(v[i], f"{n}, {k}", k) for (n, k), v in OURS.items()]
    rows.sort(reverse=True)
    for y, (s, name, kind) in enumerate(rows):
        c, m, size = STYLE[kind]
        ax.barh(y, s, color=c, height=0.72)
        ours = kind != "reference"
        ax.text(s + 0.4, y, f"{s:.2f}", va="center", fontsize=6.5, color=c if ours else "#333333", fontweight="bold" if ours else "normal")
    ax.set_yticks(range(len(rows)), [f"{r[1]}  {n+1:>2}" for n, r in enumerate(rows)], fontsize=7)
    for lab, r in zip(ax.get_yticklabels(), rows):
        if r[2] != "reference":
            lab.set_color(STYLE[r[2]][0]); lab.set_fontweight("bold")
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(50, 95)
    ax.set_xticks([50, 60, 70, 80, 90])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Macro-F1 (%)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=STYLE[k][0], label=l) for k, l in [("adapted", "Adapted"), ("generic", "Generic"), ("reference", "Reference")]], loc="lower center", ncol=3, fontsize=8, frameon=False)
fig.tight_layout(w_pad=0.6, rect=(0, 0.035, 1, 1))
fig.savefig(ROOT + "/results/fig_ranking30_bars.pdf")
fig.savefig(ROOT + "/results/fig_ranking30_bars.png", dpi=170)
