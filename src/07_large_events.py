"""Step 7: why are M>=6 events underestimated? Exploratory diagnostics (no model is tuned on test data).
 A. distance-corrected features vs magnitude (do the features themselves saturate?)
 B. the M>=6 test records: where do their features sit relative to smaller events?
 C. error vs window length for the M>=6 test records
 D. leave-one-event-out on the training-period M>=6 events (is it only a test-period problem?)
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 200)
f = pd.read_csv("data/features.csv")
NAMES = ["log_pd", "tau_c", "log_pga", "log_pgv", "log_cav", "log_iv2", "log_e1", "log_e2", "log_e3",
         "f_dom", "log_snr", "vh_ratio", "log_pd_h", "log_pv_z", "log_dist"]
BINS, LAB = [3.4, 4, 4.5, 5, 5.5, 6, 7, 9], ["3.5-4", "4-4.5", "4.5-5", "5-5.5", "5.5-6", "6-7", "7+"]
FEATS = ["log_pd", "log_pga", "log_e1", "tau_c"]

# ---- A. distance-corrected features by magnitude bin (distance slope fitted on TRAIN, M<5 only)
print("A. median distance-corrected feature by magnitude bin (all splits; n = records)")
fig, ax = plt.subplots(2, 4, figsize=(16, 7))
for r, W in enumerate((1, 4)):
    g = f[f.window == W].copy(); g["bin"] = pd.cut(g.M, BINS, labels=LAB)
    tr = g[(g.split == "train") & (g.M < 5)]
    rows = {}
    for c, name in enumerate(FEATS):
        A = np.c_[np.ones(len(tr)), tr.log_dist, tr.M]; b = np.linalg.lstsq(A, tr[name], rcond=None)[0]
        g["c_" + name] = g[name] - b[1] * g.log_dist
        rows[name] = g.groupby("bin", observed=True)["c_" + name].median()
        a = ax[r, c]; a.scatter(g.M, g["c_" + name], s=3, alpha=.15, c="gray")
        big = g[g.M >= 6]; a.scatter(big.M, big["c_" + name], s=25, c="red", label="M>=6")
        a.plot([float(x.split("-")[0].rstrip("+")) + (0.25 if "-" in x else 0.3) for x in rows[name].index], rows[name].values, "b-o", label="bin median")
        a.set_title(f"{name} (dist-corrected), {W} s"); a.set_xlabel("catalogue M")
    out = pd.DataFrame(rows); out["n"] = g.groupby("bin", observed=True).size()
    print(f"\nwindow {W} s"); print(out.round(2).to_string())
ax[0, 0].legend(); plt.tight_layout(); plt.savefig("results/figs/saturation.png", dpi=120); plt.close()

# ---- B. the M>=6 test records
g4 = f[f.window == 4].set_index("k")
big = g4[(g4.split == "test") & (g4.M >= 6)]
print("\nB. M>=6 test records (4 s window):")
print(big[["EventID", "station", "M", "Type", "dist_km", "log_pd", "log_pga", "log_e1", "tau_c", "log_snr"]].round(2).to_string())
ref = g4[(g4.split == "train")]
for lo, hi in ((3.5, 4), (5, 6), (6, 7)):
    s = ref[(ref.M >= lo) & (ref.M < hi)]
    print(f"train M{lo}-{hi}: n={len(s)}, median dist {s.dist_km.median():.0f} km, median log_pd {s.log_pd.median():.2f}, log_pga {s.log_pga.median():.2f}")

# ---- C. error vs window length for the M>=6 test records (mean prediction over seeds)
P = pd.read_csv("results/preds.csv.gz"); P = P[(P.split == "test") & (P.y >= 6)]
P["err"] = P.pred - P.y
print("\nC. error (pred-true) vs window, per M>=6 test record (mean over seeds):")
for (m, v) in (("mlp", "nodist"), ("mlp", "dist"), ("rf", "dist"), ("ridge", "dist")):
    t = P[(P.model == m) & (P.variant == v)].groupby(["y", "window"]).err.mean().unstack("window").round(2)
    print(f"[{m}, {v}]"); print(t.to_string())

# ---- D. leave-one-event-out for the training-period M>=6 events (train on the other train events only)
tr4 = f[(f.window == 4) & (f.split == "train")]
evs = tr4[tr4.M >= 6].groupby("EventID").agg(M=("M", "first"), n=("M", "size"))
print("\nD. leave-one-event-out, training-period M>=6 events (4 s window): error pred-true")
rows = []
for eid, e in evs.iterrows():
    for variant, cols in (("nodist", NAMES[:-1]), ("dist", NAMES)):
        a, b = tr4[tr4.EventID != eid], tr4[tr4.EventID == eid]
        sc = StandardScaler().fit(a[cols])
        rf = RandomForestRegressor(200, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(sc.transform(a[cols]), a.M)
        rd = Ridge(alpha=10).fit(sc.transform(a[cols]), a.M)
        rows.append((eid, e.M, e.n, variant, (rf.predict(sc.transform(b[cols])) - b.M).mean(), (rd.predict(sc.transform(b[cols])) - b.M).mean()))
d = pd.DataFrame(rows, columns=["EventID", "M", "n_rec", "variant", "rf_err", "ridge_err"]).round(2)
print(d.to_string(index=False))
