"""Step 2: download Kandilli accelerograms for every pair in data/pairs.csv. Resumable.
One POST per event (all its stations). Saves data/waveforms/<event>_<station>.npz with acceleration in m/s^2,
channel order Z,N,E, window origin-15 s .. origin+75 s. Status per pair goes to data/download_log.csv.
Usage: python src/02_download.py [--limit N_EVENTS] [--workers 4]
"""
import argparse, csv, io, os, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
from obspy import read, UTCDateTime

URL = "http://eida.koeri.boun.edu.tr/fdsnws/dataselect/1/query"
PRE, POST = 15, 75
OUT, LOG = "data/waveforms", "data/download_log.csv"
os.makedirs(OUT, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()

pairs = pd.read_csv("data/pairs.csv", parse_dates=["t"])
ch = pd.read_csv("data/ko_channels.txt", sep="|")
ch.columns = [c.lstrip("#") for c in ch.columns]
ch["s"], ch["e"] = pd.to_datetime(ch.StartTime), pd.to_datetime(ch.EndTime).fillna(pd.Timestamp("2100-01-01"))


def scales(sta, t):  # counts per m/s^2 for Z,N,E at origin time t
    r = ch[(ch.Station == sta) & (ch.s <= t) & (ch.e >= t)]
    out = []
    for c in ("HNZ", "HNN", "HNE"):
        x = r[r.Channel == c].Scale
        if x.empty:
            return None
        out.append(float(x.iloc[-1]))
    return np.array(out)


done = set()
if os.path.exists(LOG):
    l = pd.read_csv(LOG)
    done = set(zip(l.event, l.station))
lock = threading.Lock()
logf = open(LOG, "a", newline="")
logw = csv.writer(logf)
if not done:
    logw.writerow(["event", "station", "status"])


def log(ev, sta, status):
    with lock:
        logw.writerow([ev, sta, status])
        logf.flush()


def post(body):
    for k in range(5):
        try:
            r = requests.post(URL, data=body.encode(), timeout=120)
            if r.status_code in (200, 204):
                return r.content if r.status_code == 200 else b""
            if r.status_code == 400:
                return b""
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    return None  # gave up: leave pairs unlogged so a rerun retries them


def process(sub, ev, s, t0, a, b):
    """Return status string; writes npz when ok."""
    sc = scales(s, t0)
    if sc is None:
        return "no_sensitivity"
    tr = {}
    for c in ("Z", "N", "E"):
        x = sub.select(channel="HN" + c).copy()
        if len(x) == 0:
            return "missing_channel" if tr or len(sub) else "nodata"
        x.merge(method=1, fill_value=None)
        x = x[0]
        if np.ma.is_masked(x.data):
            return "gap"
        tr[c] = x.slice(UTCDateTime(a), UTCDateTime(b))
    if {t.stats.sampling_rate for t in tr.values()} != {100.0}:
        return "bad_rate"
    start = max(t.stats.starttime for t in tr.values())
    n = min(int(round((t.stats.endtime - start) * 100)) + 1 for t in tr.values())
    if n < 3000:  # under 30 s: too short for picking + a 4 s window
        return "short"
    acc = np.stack([tr[c].data[int(round((start - tr[c].stats.starttime) * 100)):][:n] for c in "ZNE"])
    acc = (acc / sc[:, None]).astype(np.float32)
    np.savez_compressed(f"{OUT}/{ev}_{s}.npz", acc=acc, t0=str(start), fs=100.0, scale=sc)
    return "ok"


def do_event(item):
    ev, g = item
    g = g[[(ev, s) not in done for s in g.station]]
    if g.empty:
        return
    t0 = g.t.iloc[0]
    a, b = t0 - pd.Timedelta(seconds=PRE), t0 + pd.Timedelta(seconds=POST)
    fmt = lambda x: x.strftime("%Y-%m-%dT%H:%M:%S")
    raw = post("\n".join(f"KO {s} -- HN? {fmt(a)} {fmt(b)}" for s in g.station))
    if raw is None:
        return
    st = read(io.BytesIO(raw)) if raw else None
    for s in g.station:
        sub = st.select(station=s) if st is not None else None
        log(ev, s, "nodata" if sub is None or len(sub) == 0 else process(sub, ev, s, t0, a, b))


events = list(pairs.groupby("EventID"))
if args.limit:
    events = events[-args.limit:]  # most recent events first-ish; fine for a smoke test
t_start = time.time()
with ThreadPoolExecutor(args.workers) as ex:
    for i, _ in enumerate(ex.map(do_event, events)):
        if i % 100 == 0:
            print(f"{i}/{len(events)} events, {time.time()-t_start:.0f}s", flush=True)
logf.close()
print("finished")
