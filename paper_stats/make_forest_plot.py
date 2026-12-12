"""Forest plot with the gain of the adapted model (macro F1) and the 95% CI.
Needs results/paired_patient_bootstrap.csv (run paired_patient_bootstrap.py first)."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = ROOT + "/results/"
df = pd.read_csv(D + "paired_patient_bootstrap.csv")
exps = ["DINOv2 ViT-S/14", "DINO ViT-S/16", "DINOv2 ViT-B/14"]
# colorblind friendly colors (Okabe-Ito)
STYLE = {"frozen": dict(color="#0072B2", marker="o"),
         "fine-tuned": dict(color="#D55E00", marker="s")}
INK, MUTED = "#222222", "#6b6b6b"

fig, ax = plt.subplots(figsize=(5.6, 3.0), dpi=300)
offset = {"frozen": 0.17, "fine-tuned": -0.17}
for i, e in enumerate(exps):
    y0 = len(exps) - 1 - i
    for s, st in STYLE.items():
        y = y0 + offset[s]
        r = df[(df.experiment == e) & (df.strategy == s)]
        m = r[r.level == "mean of 3 seeds"].iloc[0]
        seeds = r[r.level != "mean of 3 seeds"]
        ax.scatter(seeds.delta, [y] * len(seeds), s=9, color=st["color"], alpha=0.45,
                   marker=st["marker"], linewidths=0, zorder=2)
        ax.hlines(y, m.ci_lo, m.ci_hi, color=st["color"], lw=1.6, zorder=3)
        ax.scatter([m.delta], [y], s=34, color=st["color"], marker=st["marker"],
                   edgecolors="white", linewidths=0.8, zorder=4)
        ax.text(m.ci_hi + 0.3, y, f"+{m.delta:.1f} [{m.ci_lo:.1f}, {m.ci_hi:.1f}]",
                va="center", fontsize=6.5, color=INK)
ax.axvline(0, color=MUTED, lw=0.8, ls="--", zorder=1)
ax.set_yticks(range(len(exps)))
ax.set_yticklabels(exps[::-1], fontsize=8, color=INK)
ax.set_xlim(-2, 18.5)
ax.set_ylim(-0.6, len(exps) - 0.4)
ax.set_xlabel(r"Macro-F1 gain, adapted $-$ generic (percentage points)", fontsize=8, color=INK)
ax.tick_params(axis="x", labelsize=7, colors=MUTED, length=2)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="#e5e5e5", lw=0.5, zorder=0)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#bbbbbb")
h = [plt.Line2D([], [], color=st["color"], marker=st["marker"], lw=1.6, ms=5, label=s)
     for s, st in STYLE.items()]
h.append(plt.Line2D([], [], color=MUTED, marker="o", lw=0, ms=3, alpha=0.6, label="individual seeds"))
ax.legend(handles=h, fontsize=6.5, frameon=False, loc="lower right", ncol=1)
fig.tight_layout()
fig.savefig(D + "fig_gain_forest.png", bbox_inches="tight")
fig.savefig(D + "fig_gain_forest.pdf", bbox_inches="tight")
print("saved")
