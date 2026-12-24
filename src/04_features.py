"""Step 4: features at 1-4 s after the P pick, plus 4 s raw windows for the CNN.
Reads data/picks.csv (status ok) + data/waveforms/*.npz. Writes
  data/features.csv     one row per (record, window length): 15 features + meta, column k = record index
  data/cnn_windows.npz  X (N,3,400) baseline-removed acceleration m/s^2 (Z,N,E), 4 s from the pick
Usage: python src/04_features.py [--selftest]
"""
import sys
import numpy as np, pandas as pd
from scipy.signal import butter, sosfilt
from scipy.integrate import cumulative_trapezoid as cumtrapz

FS = 100
HP = butter(2, 0.075, "highpass", fs=FS, output="sos")      # causal, as a real-time system would run it
HP5 = butter(2, 0.5, "highpass", fs=FS, output="sos")       # tau_c only: at 0.075 Hz low-frequency noise inflates tau_c of small events (checked: tau_c fell with M)
BP = butter(4, [1, 20], "bandpass", fs=FS, output="sos")    # for the SNR only (same band as the picker)
BANDS = [(0.5, 2), (2, 5), (5, 15)]
WINS = (1, 2, 3, 4)
NAMES = ["log_pd", "tau_c", "log_pga", "log_pgv", "log_cav", "log_iv2", "log_e1", "log_e2", "log_e3",
         "f_dom", "log_snr", "vh_ratio", "log_pd_h", "log_pv_z", "log_dist"]
L = lambda x: float(np.log10(x + 1e-20))


def prep(acc, i):
    """Remove pre-P mean, high-pass, integrate to velocity and displacement (each re-high-passed)."""
    a = sosfilt(HP, acc - acc[:, :max(i - 100, 1)].mean(1, keepdims=True), axis=1)
    v = sosfilt(HP, cumtrapz(a, dx=1 / FS, axis=1, initial=0), axis=1)
    d = sosfilt(HP, cumtrapz(v, dx=1 / FS, axis=1, initial=0), axis=1)
    a5 = sosfilt(HP5, acc[0] - acc[0, :max(i - 100, 1)].mean(), axis=0)
    v5 = sosfilt(HP5, cumtrapz(a5, dx=1 / FS, initial=0))
    d5 = sosfilt(HP5, cumtrapz(v5, dx=1 / FS, initial=0))
    return a, v, d, v5, d5


def features(a, v, d, v5, d5, bpz, i, W, dist_km):
    s = slice(i, i + W * FS)
    n3 = lambda x: np.sqrt((x[:, s] ** 2).sum(0))                  # 3-component vector norm
    az, vz, dz = a[0, s], v[0, s], d[0, s]
    pga, pgv = n3(a).max(), n3(v).max()
    nz, n = slice(i - 400, i - 5), W * FS                          # tau_c: subtract the pre-P noise power
    sv = max((v5[s] ** 2).sum() - (v5[nz] ** 2).mean() * n, 1e-30)
    sd = max((d5[s] ** 2).sum() - (d5[nz] ** 2).mean() * n, 1e-30)
    # clipped: when noise subtraction leaves ~0 energy tau_c is undefined (gave 1e-15..1e10 in ~0.1% of records, wrecking the linear baseline)
    tau_c = float(np.clip(2 * np.pi / np.sqrt(sv / sd), 0.05, 5.0))  # dt cancels in the ratio
    nf = 1024
    spec = np.abs(np.fft.rfft(az * np.hanning(len(az)), nf)) ** 2
    f = np.fft.rfftfreq(nf, 1 / FS)
    band = [spec[(f >= lo) & (f < hi)].sum() for lo, hi in BANDS]
    m = (f >= 0.5) & (f <= 20)
    noise = np.sqrt(np.mean(bpz[max(i - 400, 0):i - 5] ** 2))
    h_a = np.sqrt((a[1:, s] ** 2).sum(0)).max()
    return [L(np.abs(dz).max()), tau_c, L(pga), L(pgv), L(n3(a).sum() / FS), L((n3(v) ** 2).sum() / FS),
            *[L(b) for b in band], f[m][np.argmax(spec[m])],
            L(np.sqrt(np.mean(bpz[s] ** 2)) / (noise + 1e-20)), np.abs(az).max() / (h_a + 1e-20),
            L(np.sqrt((d[1:, s] ** 2).sum(0)).max()), L(np.abs(vz).max()), L(dist_km)]


def selftest():
    """Pure 2 Hz sine displacement of 1 mm starting at sample 2000: Pd~1e-3 m, tau_c~0.5 s, PGA~1e-3*w^2."""
    t = np.arange(9000) / FS
    w = 2 * np.pi * 2
    ramp = np.clip((t - 20) / 1.0, 0, 1)
    d0 = 1e-3 * (3 * ramp ** 2 - 2 * ramp ** 3) * np.sin(w * (t - 20))  # smooth onset: a hard start makes an acceleration spike
    acc = np.stack([np.gradient(np.gradient(d0, 1 / FS), 1 / FS)] * 3)
    a, v, d, v5, d5 = prep(acc, 2000)
    out = dict(zip(NAMES, features(a, v, d, v5, d5, sosfilt(BP, acc[0]), 2000, 2, 50.0)))
    assert abs(10 ** out["log_pd"] - 1e-3) / 1e-3 < 0.15, out
    assert abs(out["tau_c"] - 0.5) < 0.05, out
    assert abs(10 ** out["log_pga"] / (np.sqrt(3) * 1e-3 * w ** 2) - 1) < 0.15, out
    assert abs(out["f_dom"] - 2.0) < 0.6, out
    print("selftest ok", {k: round(x, 3) for k, x in out.items()})


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    p = pd.read_csv("data/picks.csv", parse_dates=["t"])
    p = p[p.status == "ok"].reset_index(drop=True)
    p["split"] = np.where(p.t < "2021-01-01", "train", np.where(p.t < "2022-01-01", "val", "test"))
    rows, X = [], np.zeros((len(p), 3, 400), np.float32)
    for k, r in enumerate(p.itertuples()):
        acc = np.load(f"data/waveforms/{r.EventID}_{r.station}.npz")["acc"].astype(np.float64)
        i = int(r.pick_idx)
        a, v, d, v5, d5 = prep(acc, i)
        bpz = sosfilt(BP, acc[0] - acc[0].mean())
        X[k] = acc[:, i:i + 400] - acc[:, :max(i - 100, 1)].mean(1, keepdims=True)
        for W in WINS:
            rows.append([k, W, *features(a, v, d, v5, d5, bpz, i, W, r.dist_km)])
    f = pd.DataFrame(rows, columns=["k", "window", *NAMES])
    meta = p[["EventID", "station", "t", "M", "Type", "dist_km", "split"]].reset_index().rename(columns={"index": "k"})
    f = f.merge(meta, on="k")
    f.to_csv("data/features.csv", index=False)
    np.savez_compressed("data/cnn_windows.npz", X=X)
    print(f.shape, "feature rows;", len(p), "records")
    print("non-finite values:", int((~np.isfinite(f[NAMES].values)).sum()))
    print(f[f.window == 2][NAMES].describe().loc[["min", "50%", "max"]].round(2).T)
