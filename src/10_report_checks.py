"""Step 10: two checks quoted in the progress report (4 s window, test set).
 A. event-level bootstrap of the MAE difference to the Random Forest (records of one event are not independent)
 B. how many windows already contain the S wave (estimate: Vp 6 km/s, Vp/Vs 1.73), and MAE without those records
"""
import numpy as np, pandas as pd

VP, VPVS, W = 6.0, 1.73, 4
p = pd.read_csv("data/picks.csv"); p = p[p.status == "ok"].reset_index(drop=True)  # row number = k in 04_features.py
p["s_minus_p"] = np.hypot(p.dist_km, p.Depth) * (VPVS - 1) / VP
P = pd.read_csv("results/preds.csv.gz")
P = P[(P.split == "test") & (P.window == W) & P.model.isin(["rf", "mlp", "cnn"])].join(p[["EventID", "M", "s_minus_p"]], on="k")
assert np.allclose(P.y, P.M)  # predictions and picks refer to the same records
P["ae"] = (P.y - P.pred).abs()

print("A. MAE difference to Random Forest, 95% interval over 1000 event resamples")
for v in ("dist", "nodist"):
    a = P[P.variant == v].groupby(["model", "EventID", "k"]).ae.mean().unstack("model")
    for m in ("mlp", "cnn"):
        d = (a[m] - a.rf).groupby("EventID").agg(["sum", "size"]).values
        rng = np.random.default_rng(0)
        b = [s[:, 0].sum() / s[:, 1].sum() for s in (d[rng.integers(0, len(d), len(d))] for _ in range(1000))]
        print(f"  {v:6s} {m} - rf: {d[:, 0].sum() / d[:, 1].sum():+.4f}  [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]")

r = P.drop_duplicates("k")
print(f"\nB. S expected inside the {W} s window: {(r.s_minus_p < W).sum()} of {len(r)} test records ({(r.s_minus_p < W).mean():.1%})")
print(P[P.s_minus_p >= W].groupby(["variant", "model"]).ae.mean().unstack().round(3).to_string())
print(r[r.y >= 6][["EventID", "y", "s_minus_p"]].round(1).to_string(index=False))
