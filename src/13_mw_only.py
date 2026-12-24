"""Step 13: does mixing Mw and ML magnitudes in one target matter? (4 s window, Random Forest and MLP)
Three training sets, all scored on the same Mw test records:
  mixed       all training records, as in 05_models.py
  mixed_small random mixed records, as many as in mw_only (separates "one scale" from "less data")
  mw_only     Mw training records only (validation for early stopping also Mw only)
Writes results/mw_only.csv. The CNN is not included (slow to train).
"""
import ast, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

src = ast.parse(open("src/05_models.py", encoding="utf-8").read())   # importing 05_models would start the full training
want = {"MLP", "train_nn"}
exec(compile(ast.Module([n for n in src.body if getattr(n, "name", "") in want], []), "05_models", "exec"))
PATIENCE, EPOCHS, SEEDS = 15, 150, range(5)                          # same values as 05_models.py
NAMES = ast.literal_eval(next(n.value for n in src.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "NAMES"))
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))

f = pd.read_csv("data/features.csv"); f = f[f.window == 4].sort_values("k").reset_index(drop=True)
f["mw"] = f.Type.str.lower() == "mw"
tr, va, te = (f[f.split == s] for s in ("train", "val", "test")); te = te[te.mw]
sets = {"mixed": (tr, va), "mixed_small": (tr.sample(int(tr.mw.sum()), random_state=0), va), "mw_only": (tr[tr.mw], va[va.mw])}
rows = []
for variant, cols in (("dist", NAMES), ("nodist", NAMES[:-1])):
    for name, (a, v) in sets.items():
        sc = StandardScaler().fit(a[cols]); A, V, T = (sc.transform(d[cols]) for d in (a, v, te)); mu = a.M.mean()
        for s in SEEDS:
            rf = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=max(1, (os.cpu_count() or 4) // 2), random_state=s).fit(A, a.M)
            torch.manual_seed(s)
            _, (p,), _ = train_nn(MLP(len(cols)), (A, a.M.values - mu), (V, v.M.values - mu), [(T, te.M.values - mu)], EPOCHS, s)
            for m, q in (("rf", rf.predict(T)), ("mlp", p + mu)):
                rows.append(pd.DataFrame({"model": m, "variant": variant, "train": name, "EventID": te.EventID.values, "k": te.k.values, "err": q - te.M.values}))
R = pd.concat(rows); R["ae"] = R.err.abs()
t = R.groupby(["variant", "model", "train"]).agg(MAE=("ae", "mean"), bias=("err", "mean")).round(4)
print("training records:", {k: len(a) for k, (a, _) in sets.items()}, "| Mw test records:", len(te))
# 95% interval of the MAE difference, resampling test events
for (variant, model, name), _ in t.iterrows():
    g = R[(R.variant == variant) & (R.model == model)].groupby(["train", "EventID", "k"]).ae.mean().unstack("train")
    d = (g[name] - g["mixed"]).groupby("EventID").agg(["sum", "size"]).values; rng = np.random.default_rng(0)
    b = [x[:, 0].sum() / x[:, 1].sum() for x in (d[rng.integers(0, len(d), len(d))] for _ in range(1000))]
    t.loc[(variant, model, name), ["vs_mixed", "low", "high"]] = [d[:, 0].sum() / d[:, 1].sum(), *np.percentile(b, [2.5, 97.5])]
t = t.round(4); t.to_csv("results/mw_only.csv"); print(t.to_string())
old = pd.read_csv("results/mae_by_magtype.csv"); print("\n05_models.py on the same Mw records:\n", old[(old.window == 4) & old.model.isin(["rf", "mlp"])].to_string(index=False))
