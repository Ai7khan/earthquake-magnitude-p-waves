"""Step 12: figures for the poster (docs/project_presentation_poster/figures), all from saved results."""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, CM = "docs/project_presentation_poster/figures/", 1 / 2.54
NAVY, RED, PALE, INK, MUTE, GRID = "#15375C", "#B5412F", "#9DBAD3", "#203344", "#4F6170", "#CEDCE6"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400})
M = pd.read_csv("results/metrics_test.csv")
mae = lambda m, v, w=4: float(M[(M.model == m) & (M.variant == v) & (M.window == w)].MAE_mean.iloc[0])

# A. test MAE at 4 s
rows = [("MLP", "mlp", "mlp"), ("Random Forest", "rf", "rf"), ("1D-CNN", "cnn", "cnn"), ("Classical formula*", "pd_formula", "tauc_formula")]
fig, ax = plt.subplots(figsize=(10.9 * CM, 7.0 * CM))
for i, (lab, d, n) in enumerate(rows):
    for v, y, c in ((mae(d, "dist"), i - .2, NAVY), (mae(n, "nodist"), i + .2, PALE)):
        ax.barh(y, v, .36, color=c); ax.text(v + .005, y, f"{v:.3f}", va="center", fontsize=12.5)
g = mae("mean", "-"); ax.barh(4, g, .36, color="#8A97A3"); ax.text(g + .005, 4, f"{g:.3f}", va="center", fontsize=12.5)
ax.set_yticks(range(5), [r[0] for r in rows] + ["Guess the mean"]); ax.invert_yaxis(); ax.set_xlim(0, .385); ax.set_xticks([])
ax.spines["bottom"].set_visible(False); ax.tick_params(length=0)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=NAVY), plt.Rectangle((0, 0), 1, 1, color=PALE)], labels=["distance known", "distance not given"],
          loc="lower center", bbox_to_anchor=(.32, 1.0), ncol=2, frameon=False, fontsize=12.5, handlelength=1, columnspacing=1.2, borderpad=0)
fig.subplots_adjust(.375, .02, .995, .90); fig.savefig(OUT + "mae.png"); plt.close()

# B. MAE against window length, distance known
fig, ax = plt.subplots(figsize=(8.0 * CM, 7.0 * CM))
for m, lab, c, mk, ls in (("cnn", "1D-CNN", "#B5760F", "s", "-"), ("rf", "Random Forest", "#0B8F6A", "D", "-"), ("mlp", "MLP", "#2A6FB5", "o", "--")):
    ax.plot((1, 2, 3, 4), [mae(m, "dist", w) for w in (1, 2, 3, 4)], color=c, marker=mk, ls=ls, lw=2.2, ms=7, mec="white", mew=1, label=lab)
ax.set_xticks((1, 2, 3, 4)); ax.set_xlabel("seconds of P-wave used"); ax.set_ylabel("MAE (axis starts at 0.16)"); ax.set_ylim(.16, .26); ax.set_yticks((.16, .18, .20, .22, .24, .26))
ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(length=0); ax.legend(frameon=False, fontsize=12.5, handlelength=1.6, borderpad=0, loc="upper right")
fig.subplots_adjust(.225, .185, .985, .97); fig.savefig(OUT + "window.png"); plt.close()

# C. true against predicted, MLP 4 s, distance known, mean of 5 seeds
P = pd.read_csv("results/preds.csv.gz"); P = P[(P.split == "test") & (P.model == "mlp") & (P.variant == "dist") & (P.window == 4)].groupby("k").agg(y=("y", "first"), p=("pred", "mean"))
fig, ax = plt.subplots(figsize=(8.9 * CM, 7.0 * CM))
s, b = P[P.y < 6], P[P.y >= 6]
jit = np.random.default_rng(0).uniform(-.04, .04, len(s))   # catalogue magnitudes have one decimal: small horizontal jitter
ax.scatter(s.y + jit, s.p, s=5, color=NAVY, alpha=.22, lw=0); ax.plot((3.3, 8), (3.3, 8), color=MUTE, lw=1.3, ls="--")
ax.scatter(b.y, b.p, s=55, color=RED, ec="white", lw=1, zorder=3)
ax.text(6.05, 6.75, "perfect\nprediction", color=MUTE, fontsize=12, ha="right"); ax.text(8.0, 4.25, "M ≥ 6: all four\ntoo low", ha="right", va="top", fontsize=12.5, weight="bold")
ax.set(xlim=(3.3, 8.05), ylim=(3.3, 8.05), xticks=range(4, 9), yticks=range(4, 9)); ax.set_xlabel("true magnitude"); ax.set_ylabel("predicted magnitude"); ax.tick_params(length=0); ax.grid(color=GRID, lw=.6)
fig.subplots_adjust(.155, .185, .985, .97); fig.savefig(OUT + "scatter.png"); plt.close()
print(b, "\nrecords drawn:", len(P))

# D. example record: what the model sees
q = pd.read_csv("data/picks.csv"); q = q[(q.EventID == 476470) & (q.station == "ODEM")].iloc[0]; i = int(q.pick_idx)
acc = np.load("data/waveforms/476470_ODEM.npz")["acc"]; x = acc[1] - acc[1, :i - 100].mean(); t = (np.arange(len(x)) - i) / 100; k = (t > -3.5) & (t < 22); x = x / np.abs(x[k]).max()
fig, ax = plt.subplots(figsize=(18.8 * CM, 2.75 * CM))
ax.axvspan(0, 4, color="#F3D48F", lw=0); ax.plot(t[k], x[k], color=NAVY, lw=.8); ax.set_xlim(-3.5, 22); ax.set_ylim(-1.05, 1.75); ax.axis("off")
ax.text(2, 1.2, "4 s we use", ha="center", weight="bold", fontsize=13); ax.text(-.2, .45, "P-wave\narrives", ha="right", fontsize=12.5); ax.text(7.3, 1.2, "S-wave: stronger shaking", fontsize=13, weight="bold")
ax.text(22, 1.2, f"M{q.M}, {q.dist_km:.0f} km away", ha="right", fontsize=12.5, color=MUTE)
fig.subplots_adjust(0, 0, 1, 1); fig.savefig(OUT + "waveform.png"); plt.close()
