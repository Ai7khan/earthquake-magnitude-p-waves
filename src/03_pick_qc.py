"""Step 3: P-pick (STA/LTA + AIC on vertical) and quality control for every downloaded record.
Writes data/picks.csv; status 'ok' rows go on to feature extraction.
Usage: python src/03_pick_qc.py            (all downloaded records)
       python src/03_pick_qc.py --selftest (synthetic check of the picker)
"""
import sys
import numpy as np, pandas as pd
from scipy.signal import butter, sosfilt
from obspy.signal.trigger import classic_sta_lta

FS = 100                     # Hz
VP = 6.0                     # km/s, crude crustal P speed for the sanity check
TOL = 3.0                    # s, search half-width around the expected P
TP_SHIFT = 1.0               # s, measured: on clean records (SNR>30) picks sit ~1 s after distance/VP (catalog origin time + simple velocity); energy onset matches the pick to 0.01 s
SNR_MIN, POST_MIN = 3.0, 5.0 # min SNR (4 s after / up to 4 s before P); min seconds of record after the pick
CLIP = 0.98 * 2 ** 23        # 24-bit digitiser full scale, in counts
SOS = butter(4, [1, 20], btype="bandpass", fs=FS, output="sos")


def pick_p(z, lo=0, hi=None):
    """P onset index in vertical trace z, or None. Trigger is searched only in samples [lo, hi) (around the
    theoretical P) because the first trigger in a whole record is usually a noise spike. Causal filter avoids ringing."""
    x = sosfilt(SOS, z - z.mean())
    r = classic_sta_lta(x, int(0.5 * FS), int(10 * FS))
    a, b = max(lo, 10 * FS), len(x) if hi is None else hi
    hit = np.flatnonzero(r[a:b] >= 3.0)
    if hit.size == 0:
        return None
    trig = hit[0] + a
    lo, hi = max(trig - 2 * FS, 20), min(trig + FS // 2, len(x) - 20)  # AIC search window: -2 s .. +0.5 s (weak onsets trigger late)
    seg = x[lo:hi]
    n = len(seg)
    aic = [k * np.log(np.var(seg[:k]) + 1e-30) + (n - k - 1) * np.log(np.var(seg[k:]) + 1e-30) for k in range(2, n - 2)]
    return lo + 2 + int(np.argmin(aic))


def selftest():
    rng = np.random.default_rng(0)
    for true in (2000, 2500, 3300):
        z = rng.normal(0, 1e-4, 9000)
        t = np.arange(9000 - true) / FS
        z[true:] += 5e-3 * np.sin(2 * np.pi * 5 * t) * np.exp(-t / 3)
        got = pick_p(z, true - 300, true + 300)
        assert got is not None and abs(got - true) <= 15, (true, got)  # within 0.15 s
    print("selftest ok")


def qc(acc, scale, tp_theory_idx):
    """acc: (3,N) Z,N,E in m/s^2. Returns (status, pick_idx, snr)."""
    if np.abs(acc * scale[:, None]).max() >= CLIP:
        return "clipped", None, np.nan
    i = pick_p(acc[0], tp_theory_idx - int(TOL * FS), tp_theory_idx + int(TOL * FS))
    if i is None:
        return "no_trigger", None, np.nan
    if acc.shape[1] - i < POST_MIN * FS:
        return "short_after_pick", i, np.nan
    x = sosfilt(SOS, acc[0] - acc[0].mean())  # band-passed: raw RMS is dominated by the DC offset
    pre = x[max(0, i - 4 * FS):i - 5]
    if len(pre) < FS:
        return "short_noise", i, np.nan
    snr = np.sqrt(np.mean(x[i:i + 4 * FS] ** 2)) / (np.sqrt(np.mean(pre ** 2)) + 1e-30)
    return ("low_snr" if snr < SNR_MIN else "ok"), i, snr


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    pairs = pd.read_csv("data/pairs.csv", parse_dates=["t"])
    cat = pd.read_csv("data/afad_data.csv")[["EventID", "Depth"]]
    pairs = pairs.merge(cat, on="EventID")
    log = pd.read_csv("data/download_log.csv")
    ok = log[log.status == "ok"].rename(columns={"event": "EventID"})
    todo = pairs.merge(ok[["EventID", "station"]], on=["EventID", "station"])
    rows = []
    for r in todo.itertuples():
        f = f"data/waveforms/{r.EventID}_{r.station}.npz"
        try:
            d = np.load(f)
            acc, sc, t0 = d["acc"], d["scale"], pd.Timestamp(str(d["t0"])).tz_localize(None)
        except Exception as e:
            rows.append((r.EventID, r.station, "unreadable", np.nan, np.nan, np.nan)); continue
        hypo = np.hypot(r.dist_km, r.Depth)
        tp_idx = int(round(((r.t - t0).total_seconds() + hypo / VP + TP_SHIFT) * FS))  # theoretical P, samples from record start
        status, i, snr = qc(acc, sc, tp_idx)
        dt = (i - tp_idx) / FS if i is not None else np.nan
        rows.append((r.EventID, r.station, status, i, dt, snr))
    out = pd.DataFrame(rows, columns=["EventID", "station", "status", "pick_idx", "pick_minus_theory_s", "snr"])
    out = out.merge(pairs[["EventID", "station", "t", "M", "Type", "dist_km", "Depth"]], on=["EventID", "station"])
    out.to_csv("data/picks.csv", index=False)
    print(out.status.value_counts())
    g = out[out.status == "ok"]
    print("pick - theory (s), ok records: median %.2f, 5%% %.2f, 95%% %.2f" % tuple(g.pick_minus_theory_s.quantile([.5, .05, .95])))
