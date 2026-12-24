"""Step 8: independent check of my STA/LTA+AIC P-picker against SeisBench's pretrained PhaseNet.
PhaseNet picks are searched in the same window as mine (expected P +/- 3 s) so the comparison is like for like.
Usage: python src/08_phasenet_check.py [--n 2000] [--weights instance]
"""
import sys, time, argparse
sys.modules["torchvision"] = None   # installed torchvision does not match the installed torch; nothing here needs it
import numpy as np, pandas as pd
from obspy import Stream, Trace, UTCDateTime
import seisbench.models as sbm

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=2000); ap.add_argument("--weights", default="instance")
a = ap.parse_args()
FS, VP, SHIFT, TOL, THR = 100, 6.0, 1.0, 3.0, 0.3   # same constants as 03_pick_qc.py; THR = min PhaseNet P probability

p = pd.read_csv("data/picks.csv", parse_dates=["t"])
# sample: 50% passed-QC, 25% no_trigger, 25% low_snr, to see both agreement and what my QC rejected
s = pd.concat([p[p.status == "ok"].sample(a.n // 2, random_state=0), p[p.status == "no_trigger"].sample(a.n // 4, random_state=0),
               p[p.status == "low_snr"].sample(a.n // 4, random_state=0)])
model = sbm.PhaseNet.from_pretrained(a.weights)
rows, t0_run = [], time.time()
for i, r in enumerate(s.itertuples()):
    d = np.load(f"data/waveforms/{r.EventID}_{r.station}.npz")
    t0 = UTCDateTime(str(d["t0"]))
    st = Stream([Trace(data=d["acc"][k].astype(np.float32), header=dict(network="KO", station=r.station, channel=c, sampling_rate=FS, starttime=t0))
                 for k, c in enumerate(("HNZ", "HNN", "HNE"))])
    ann = model.annotate(st)
    tr = [x for x in ann if x.stats.channel.endswith("_P")][0]
    off = int(round((tr.stats.starttime - t0) * FS))
    prob = np.zeros(d["acc"].shape[1]); prob[off:off + len(tr.data)] = tr.data[:len(prob) - off]
    exp_idx = int(round(((r.t - pd.Timestamp(str(d["t0"])).tz_localize(None)).total_seconds() + np.hypot(r.dist_km, r.Depth) / VP + SHIFT) * FS))
    lo, hi = max(exp_idx - int(TOL * FS), 0), min(exp_idx + int(TOL * FS), len(prob))
    j = lo + int(np.argmax(prob[lo:hi])) if hi > lo else -1
    rows.append((r.EventID, r.station, r.status, r.snr, r.pick_idx, j if j >= 0 and prob[j] >= THR else np.nan, prob[j] if j >= 0 else np.nan, prob.max()))
    if i % 200 == 0:
        print(i, f"{time.time() - t0_run:.0f}s", flush=True)
o = pd.DataFrame(rows, columns=["EventID", "station", "status", "snr", "my_idx", "pn_idx", "pn_prob", "pn_maxprob"])
o["diff_s"] = (o.pn_idx - o.my_idx) / FS
o.to_csv(f"results/phasenet_check_{a.weights}.csv", index=False)
k = o[o.status == "ok"].dropna(subset=["diff_s"])
print(f"\nweights={a.weights}; records {len(o)}")
print("PhaseNet detects P in my window (prob>=%.1f): ok %.0f%%, no_trigger %.0f%%, low_snr %.0f%%" % (THR, *[100 * o[o.status == s_].pn_idx.notna().mean() for s_ in ("ok", "no_trigger", "low_snr")]))
print("on QC-passed records both pick: n=%d; PhaseNet - mine (s): median %.2f, 10%% %.2f, 90%% %.2f" % (len(k), k.diff_s.median(), *k.diff_s.quantile([.1, .9])))
print("within 0.1 s: %.0f%%, 0.2 s: %.0f%%, 0.5 s: %.0f%%" % tuple(100 * (k.diff_s.abs() <= x).mean() for x in (.1, .2, .5)))
print(k.groupby(pd.cut(k.snr, [0, 5, 10, 30, 100, 1e5]), observed=True).diff_s.agg(["median", "count"]).round(2).to_string())
