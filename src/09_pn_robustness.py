"""Step 9: does the P-picker matter? Recompute features with PhaseNet picks (instance weights) and retrain the Random Forest.
Same records, split, features and RF settings as 05_models.py; only the pick time changes (PhaseNet pick used when it is in the
expected window with prob>=0.3, otherwise mine). Compares test MAE with the features built from my picks.
"""
import sys, importlib.util
sys.modules["torchvision"] = None   # installed torchvision does not match torch; unused here
import numpy as np, pandas as pd
from obspy import Stream, Trace, UTCDateTime
from scipy.signal import sosfilt
from sklearn.ensemble import RandomForestRegressor
import seisbench.models as sbm

spec = importlib.util.spec_from_file_location("f4", "src/04_features.py"); f4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(f4)
FS, VP, SHIFT, TOL, THR = 100, 6.0, 1.0, 3.0, 0.3
p = pd.read_csv("data/picks.csv", parse_dates=["t"]); p = p[p.status == "ok"].reset_index(drop=True)  # picks.csv already has Depth
p["split"] = np.where(p.t < "2021-01-01", "train", np.where(p.t < "2022-01-01", "val", "test"))
model = sbm.PhaseNet.from_pretrained("instance")
rows, used, shifts = [], 0, []
for k, r in enumerate(p.itertuples()):
    d = np.load(f"data/waveforms/{r.EventID}_{r.station}.npz"); acc = d["acc"].astype(np.float64); t0 = UTCDateTime(str(d["t0"]))
    st = Stream([Trace(data=acc[j].astype(np.float32), header=dict(network="KO", station=r.station, channel=c, sampling_rate=FS, starttime=t0))
                 for j, c in enumerate(("HNZ", "HNN", "HNE"))])
    tr = [x for x in model.annotate(st) if x.stats.channel.endswith("_P")][0]
    off = int(round((tr.stats.starttime - t0) * FS)); prob = np.zeros(acc.shape[1]); prob[off:off + len(tr.data)] = tr.data[:len(prob) - off]
    exp = int(round(((r.t - pd.Timestamp(str(d["t0"])).tz_localize(None)).total_seconds() + np.hypot(r.dist_km, r.Depth) / VP + SHIFT) * FS))
    lo, hi = max(exp - int(TOL * FS), 0), min(exp + int(TOL * FS), len(prob)); j = lo + int(np.argmax(prob[lo:hi]))
    i = int(r.pick_idx)
    if prob[j] >= THR and 500 <= j <= acc.shape[1] - 400:
        shifts.append((j - i) / FS); used += 1; i = j
    a, v, dd, v5, d5 = f4.prep(acc, i)
    bpz = sosfilt(f4.BP, acc[0] - acc[0].mean())
    for W in f4.WINS:
        rows.append([k, W, *f4.features(a, v, dd, v5, d5, bpz, i, W, r.dist_km)])
    if k % 2000 == 0:
        print(k, flush=True)
pn = pd.DataFrame(rows, columns=["k", "window", *f4.NAMES]).merge(p[["split", "M"]].reset_index().rename(columns={"index": "k"}), on="k")
mine = pd.read_csv("data/features.csv")
mine = mine.merge(p[["EventID", "station"]].reset_index().rename(columns={"index": "k2"}), on=["EventID", "station"])  # same record order as p
print(f"\nPhaseNet pick used for {used}/{len(p)} records; shift (PN - mine, s): median {np.median(shifts):.2f}, 10% {np.percentile(shifts, 10):.2f}, 90% {np.percentile(shifts, 90):.2f}")


def rf_mae(df, cols, W):
    g = df[df.window == W]; tr, te = g[g.split == "train"], g[g.split == "test"]
    m = RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(tr[cols], tr.M)
    return float(np.abs(m.predict(te[cols]) - te.M).mean())


out = []
for W in f4.WINS:
    for name, cols in (("dist", f4.NAMES), ("nodist", f4.NAMES[:-1])):
        out.append((W, name, rf_mae(mine, cols, W), rf_mae(pn, cols, W)))
res = pd.DataFrame(out, columns=["window", "variant", "RF_mae_my_picks", "RF_mae_phasenet_picks"]).round(3)
res.to_csv("results/pn_robustness.csv", index=False); print(res.to_string(index=False))
