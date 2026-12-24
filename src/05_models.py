"""Step 5: train every model for each window length (1-4 s), with and without epicentral distance.
Baselines: mean, tau_c formula, Pd-R formula. ML: ridge, random forest, gradient boosting. ANNs: MLP, 1D-CNN (5 seeds).
Writes results/preds.csv.gz (val+test predictions) and results/curves.json, results/rf_importance.csv.
Usage: python src/05_models.py [--quick]   (quick = window 2 only, 1 seed, few epochs)
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

QUICK = "--quick" in sys.argv
SKIP_CNN = "--skip-cnn" in sys.argv   # reuse CNN rows from results/preds_cnn_cache (CNN inputs do not involve tau_c)
WINDOWS = (2,) if QUICK else (1, 2, 3, 4)
SEEDS = (0,) if QUICK else (0, 1, 2, 3, 4)
EPOCHS_MLP, EPOCHS_CNN, PATIENCE = (8, 6, 3) if QUICK else (150, 80, 15)
FS = 100
NAMES = ["log_pd", "tau_c", "log_pga", "log_pgv", "log_cav", "log_iv2", "log_e1", "log_e2", "log_e3",
         "f_dom", "log_snr", "vh_ratio", "log_pd_h", "log_pv_z", "log_dist"]
os.makedirs("results", exist_ok=True)
torch.set_num_threads(os.cpu_count() or 4)

f = pd.read_csv("data/features.csv", parse_dates=["t"])
XW = np.load("data/cnn_windows.npz")["X"]
preds, curves, imps = [], {}, []


def save(model, variant, W, seed, d, p):
    """d: table of the rows predicted (val or test); p: predictions."""
    preds.append(pd.DataFrame({"model": model, "variant": variant, "window": W, "seed": seed, "k": d.k.values,
                               "split": d.split.values, "y": d.M.values, "pred": p}))


# ---------- neural networks ----------
class MLP(nn.Module):
    def __init__(s, n):
        super().__init__()
        L, prev = [], n
        for h in (128, 64, 32):
            L += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)]
            prev = h
        s.net = nn.Sequential(*L, nn.Linear(prev, 1))

    def forward(s, x):
        return s.net(x).squeeze(1)


class CNN(nn.Module):
    def __init__(s, n_aux):
        super().__init__()
        ch, L, prev = (16, 32, 64, 64), [], 3
        for j, c in enumerate(ch):
            L += [nn.Conv1d(prev, c, 7, padding=3), nn.BatchNorm1d(c), nn.ReLU()]
            if j < 3:
                L.append(nn.MaxPool1d(2))
            prev = c
        s.conv = nn.Sequential(*L)
        s.head = nn.Sequential(nn.Linear(prev + n_aux, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(s, w, aux):
        z = s.conv(w).mean(2)                                   # global average pooling
        return s.head(torch.cat([z, aux], 1)).squeeze(1)


def train_nn(model, tr, va, others, epochs, seed, lr=1e-3, bs=128):
    """tr/va/others: tuples (inputs..., y). Early stopping on val MAE; returns best-epoch preds for va and others."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.HuberLoss(delta=0.5)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    tr, va, others = [T(a) for a in tr], [T(a) for a in va], [[T(a) for a in o] for o in others]
    g = torch.Generator().manual_seed(seed)

    def predict(ds):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(*[a[i:i + 2048] for a in ds[:-1]]) for i in range(0, len(ds[0]), 2048)]).numpy()

    best, best_state, bad, hist = 1e9, None, 0, {"train_loss": [], "val_mae": []}
    for ep in range(epochs):
        model.train()
        idx, tot = torch.randperm(len(tr[0]), generator=g), 0.0
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = loss_fn(model(*[a[b] for a in tr[:-1]]), tr[-1][b])
            loss.backward(); opt.step(); tot += loss.item() * len(b)
        mae = float(np.abs(predict(va) - va[-1].numpy()).mean())
        hist["train_loss"].append(tot / len(idx)); hist["val_mae"].append(mae)
        if mae < best - 1e-4:
            best, bad, best_state = mae, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.argmin(hist["val_mae"]))
    return predict(va), [predict(o) for o in others], hist


t_start = time.time()
for W in WINDOWS:
    g = f[f.window == W].sort_values("k").reset_index(drop=True)
    tr, va, te = (g[g.split == s] for s in ("train", "val", "test"))
    assert not (set(tr.EventID) & set(va.EventID) or set(tr.EventID) & set(te.EventID) or set(va.EventID) & set(te.EventID))
    ytr = tr.M.values
    ev = pd.concat([va, te])                                    # rows we store predictions for
    # --- baselines (fit on training rows only)
    save("mean", "-", W, 0, ev, np.full(len(ev), ytr.mean()))
    a = np.polyfit(tr.tau_c.pipe(np.log10), ytr, 1)
    save("tauc_formula", "nodist", W, 0, ev, np.polyval(a, np.log10(ev.tau_c)))
    A = lambda d: np.c_[d.log_pd, d.log_dist, np.ones(len(d))]
    c = np.linalg.lstsq(A(tr), ytr, rcond=None)[0]
    save("pd_formula", "dist", W, 0, ev, A(ev) @ c)

    for variant, cols in (("dist", NAMES), ("nodist", NAMES[:-1])):
        sc = StandardScaler().fit(tr[cols])
        Ztr, Zva, Zev = (sc.transform(d[cols]) for d in (tr, va, ev))
        # ridge: alpha picked on validation MAE
        best = min((np.abs(Ridge(alpha=al).fit(Ztr, ytr).predict(Zva) - va.M).mean(), al) for al in (0.01, 0.1, 1, 10, 100))
        save("ridge", variant, W, 0, ev, Ridge(alpha=best[1]).fit(Ztr, ytr).predict(Zev))
        # tree models
        for seed in SEEDS:
            rf = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=seed).fit(Ztr, ytr)
            save("rf", variant, W, seed, ev, rf.predict(Zev))
            if seed == 0 and variant == "dist":
                imps.append(pd.DataFrame({"window": W, "feature": cols, "importance": rf.feature_importances_}))
        hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
        save("hgb", variant, W, 0, ev, hgb.fit(Ztr, ytr).predict(Zev))
        # MLP
        for seed in SEEDS:
            torch.manual_seed(seed)
            mu = ytr.mean()
            _, (p,), h = train_nn(MLP(len(cols)), (Ztr, ytr - mu), (Zva, va.M.values - mu), [(Zev, ev.M.values - mu)], EPOCHS_MLP, seed)
            save("mlp", variant, W, seed, ev, p + mu); curves[f"mlp|{variant}|{W}|{seed}"] = h

    # CNN: raw window (zeroed after W s), per-channel peak-normalised, + log peak amplitude (+ log distance in the 'dist' variant)
    if SKIP_CNN:
        print(f"window {W}s done (cnn reused), {time.time() - t_start:.0f}s", flush=True); continue
    Xw = XW.copy(); Xw[:, :, W * FS:] = 0
    peak = np.log10(np.sqrt((Xw ** 2).sum(1)).max(1) + 1e-20)
    Xn = Xw / (np.abs(Xw).max(2, keepdims=True) + 1e-20)
    for variant in ("nodist", "dist"):
        aux = lambda d: np.c_[peak[d.k.values], d.log_dist.values] if variant == "dist" else peak[d.k.values][:, None]
        sa = StandardScaler().fit(aux(tr))
        Atr, Ava, Aev = sa.transform(aux(tr)), sa.transform(aux(va)), sa.transform(aux(ev))
        mu = ytr.mean()
        for seed in SEEDS:
            torch.manual_seed(seed)
            _, (p,), h = train_nn(CNN(Atr.shape[1]), (Xn[tr.k.values], Atr, ytr - mu), (Xn[va.k.values], Ava, va.M.values - mu),
                                  [(Xn[ev.k.values], Aev, ev.M.values - mu)], EPOCHS_CNN, seed)
            save("cnn", variant, W, seed, ev, p + mu); curves[f"cnn|{variant}|{W}|{seed}"] = h
    print(f"window {W}s done, {time.time() - t_start:.0f}s", flush=True)

if SKIP_CNN:
    old = pd.read_csv("results/preds_cnn_cache.csv.gz"); preds.append(old[old.model == "cnn"])
    curves.update({k: v for k, v in json.load(open("results/curves_cnn_cache.json")).items() if k.startswith("cnn|")})
out = pd.concat(preds)
out.to_csv("results/preds_quick.csv.gz" if QUICK else "results/preds.csv.gz", index=False)
json.dump(curves, open("results/curves_quick.json" if QUICK else "results/curves.json", "w"))
pd.concat(imps).to_csv("results/rf_importance_quick.csv" if QUICK else "results/rf_importance.csv", index=False)
v = out[out.split == "val"].assign(ae=lambda d: (d.y - d.pred).abs()).groupby(["model", "variant", "window"]).ae.mean().unstack("window").round(3)
print("\nVALIDATION MAE (mean over seeds):\n", v.to_string())
