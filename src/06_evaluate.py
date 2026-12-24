"""Step 6: metrics, magnitude-bin bias, M>=6 stress test, HGB-vs-RF decision, figures.
Reads results/preds.csv.gz (or *_quick with --quick). Writes tables to results/ and PNGs to results/figs/.
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

Q = "_quick" if "--quick" in sys.argv else ""
os.makedirs("results/figs", exist_ok=True)
P = pd.read_csv(f"results/preds{Q}.csv.gz" if Q else "results/preds.csv.gz")
typ = pd.read_csv("data/features.csv").drop_duplicates("k").set_index("k").Type.str.lower()
P["type"] = P.k.map(typ)
P["err"] = P.pred - P.y
ORDER = ["mean", "tauc_formula", "pd_formula", "ridge", "rf", "hgb", "mlp", "cnn"]
BINS = [3.4, 4, 4.5, 5, 6, 7, 9]; LAB = ["3.5-4", "4-4.5", "4.5-5", "5-6", "6-7", "7+"]


def metrics(d):
    e, y = d.err.values, d.y.values
    return pd.Series({"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                      "within0.5": (np.abs(e) <= 0.5).mean() * 100, "n": len(d)})


key = ["model", "variant", "window"]
# ---- 1. test metrics: per seed, then mean +/- std over seeds
test = P[P.split == "test"]
ps = test.groupby(key + ["seed"]).apply(metrics, include_groups=False).reset_index()
M = ps.groupby(key).agg(**{f"{m}_{s}": (m, s) for m in ("MAE", "RMSE", "R2", "within0.5") for s in ("mean", "std")}, n=("n", "first")).reset_index()
M["model"] = pd.Categorical(M.model, ORDER); M = M.sort_values(["window", "variant", "model"])
M.round(3).to_csv(f"results/metrics_test{Q}.csv", index=False)
print("TEST MAE (mean+/-std over seeds), by window:")
for v in ("nodist", "dist", "-"):
    t = M[M.variant == v]
    print(f"\n[{v}]"); print(t.assign(s=t.MAE_mean.round(3).astype(str) + "+/-" + t.MAE_std.fillna(0).round(3).astype(str)).pivot(index="model", columns="window", values="s").dropna(how="all").to_string())

# ---- 2. HGB vs RF decision on VALIDATION MAE (never on test)
val = P[P.split == "val"].groupby(["model", "variant", "window", "seed"]).apply(lambda d: d.err.abs().mean(), include_groups=False).reset_index(name="mae")
vm = val[val.model.isin(["rf", "hgb"])].groupby(["model", "variant", "window"]).mae.mean().unstack("model")
vm["hgb_wins"] = vm.hgb < vm.rf
print("\nVALIDATION MAE, hgb vs rf:\n", vm.round(3).to_string())
print("-> HGB beats RF in %d of %d (variant, window) cells" % (vm.hgb_wins.sum(), len(vm)))

# ---- 3. bias per magnitude bin (test), per model, window 4 and 1
test = test.assign(bin=pd.cut(test.y, BINS, labels=LAB))
bias = test.groupby(key + ["bin", "seed"], observed=True).err.agg(["mean", "size"]).reset_index().groupby(key + ["bin"], observed=True).agg(bias=("mean", "mean"), n=("size", "first")).reset_index()
bias.round(3).to_csv(f"results/bias_by_bin{Q}.csv", index=False)

# ---- 4. M>=6 stress test (test events): mean prediction over seeds, per record
big = test[test.y >= 6].groupby(key + ["k", "y"]).pred.mean().reset_index()
big["err"] = big.pred - big.y
big.round(2).to_csv(f"results/m6plus{Q}.csv", index=False)
b = big[(big.window == big.window.max()) & (big.variant.isin(["nodist", "-", "dist"]))].pivot_table(index=["variant", "model"], columns="y", values="err")
print("\nM>=6 test records, error (pred-true) at longest window, per model:\n", b.round(2).to_string())

# ---- 5. Mw vs ML (test)
ty = test.groupby(key + ["type", "seed"]).apply(lambda d: d.err.abs().mean(), include_groups=False).reset_index(name="mae").groupby(key + ["type"]).mae.mean().unstack("type")
ty.round(3).to_csv(f"results/mae_by_magtype{Q}.csv")

# ---- figures
W = int(P.window.max()); main = ["mean", "tauc_formula", "ridge", "rf", "hgb", "mlp", "cnn"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, v in zip(ax, ("nodist", "dist")):
    for m in main:
        t = M[(M.model == m) & (M.variant.isin([v, "-"]))].sort_values("window")
        if t.empty: continue
        a.errorbar(t.window, t.MAE_mean, yerr=t.MAE_std.fillna(0), marker="o", label=m, capsize=2)
    a.set_title(f"Test MAE vs window ({'with' if v == 'dist' else 'without'} distance)"); a.set_xlabel("seconds after P"); a.grid(alpha=.3)
ax[0].set_ylabel("MAE (magnitude units)"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"results/figs/mae_vs_window{Q}.png", dpi=130); plt.close()

show = [m for m in ("tauc_formula", "rf", "mlp", "cnn") if m in test.model.values]
fig, ax = plt.subplots(1, len(show), figsize=(3.6 * len(show), 3.8), sharex=True, sharey=True)
for a, m in zip(np.atleast_1d(ax), show):
    d = test[(test.model == m) & (test.window == W) & (test.seed == 0) & (test.variant.isin(["nodist", "-"]))]
    a.scatter(d.y, d.pred, s=4, alpha=.3); a.plot([3.3, 8], [3.3, 8], "k--", lw=1); a.set_title(f"{m}, {W} s"); a.set_xlabel("true M")
np.atleast_1d(ax)[0].set_ylabel("predicted M"); plt.tight_layout(); plt.savefig(f"results/figs/scatter{Q}.png", dpi=130); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
bb = bias[(bias.window == W) & (bias.variant.isin(["nodist", "-"])) & bias.model.isin(["tauc_formula", "ridge", "rf", "mlp", "cnn"])].pivot(index="bin", columns="model", values="bias")
bb.plot.bar(ax=ax[0]); ax[0].axhline(0, c="k", lw=.8); ax[0].set_title(f"Mean error (pred-true) by magnitude bin, {W} s"); ax[0].set_ylabel("bias")
for m in ("mlp", "cnn"):
    d = test[(test.model == m) & (test.window == W) & (test.seed == 0) & (test.variant == "nodist")]
    ax[1].scatter(d.y, d.err, s=4, alpha=.3, label=m)
ax[1].axhline(0, c="k", lw=.8); ax[1].set_xlabel("true M"); ax[1].set_ylabel("residual"); ax[1].legend(); ax[1].set_title("Residuals")
plt.tight_layout(); plt.savefig(f"results/figs/bias_residuals{Q}.png", dpi=130); plt.close()

C = json.load(open(f"results/curves{Q}.json"))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for m, a in zip(("mlp", "cnn"), ax):
    h = C[f"{m}|nodist|{W}|0"]; a.plot(h["train_loss"], label="train Huber loss"); a.plot(h["val_mae"], label="val MAE")
    a.axvline(h["best_epoch"], c="gray", ls=":"); a.set_title(f"{m} loss curves ({W} s, seed 0)"); a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig(f"results/figs/loss_curves{Q}.png", dpi=130); plt.close()

imp = pd.read_csv(f"results/rf_importance{Q}.csv"); imp = imp[imp.window == W].sort_values("importance")
plt.figure(figsize=(5.5, 4.5)); plt.barh(imp.feature, imp.importance); plt.title(f"Random Forest importance ({W} s, with distance)")
plt.tight_layout(); plt.savefig(f"results/figs/rf_importance{Q}.png", dpi=130); plt.close()
print("\nfigures written to results/figs/")
