"""Step 11: how long does one record take to process on this computer? (picking, features, ANN prediction)
Not included: telemetry, waiting for the 1-4 s window, finding the event without a catalogue origin time.
The networks are untrained copies of the 05_models.py classes: the arithmetic, and so the time, is the same.
"""
import ast, importlib.util, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy.signal import sosfilt


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


qc, f4 = load("qc", "src/03_pick_qc.py"), load("f4", "src/04_features.py")
src = ast.parse(open("src/05_models.py", encoding="utf-8").read())   # importing 05_models would start the training
exec(compile(ast.Module([n for n in src.body if isinstance(n, ast.ClassDef)], []), "05_models", "exec"))
torch.set_num_threads(1); torch.manual_seed(0)
mlp, cnn = MLP(15).eval(), CNN(2).eval()

p = pd.read_csv("data/picks.csv"); p = p[p.status == "ok"].sample(300, random_state=0)
rows = []
for r in p.itertuples():
    acc = np.load(f"data/waveforms/{r.EventID}_{r.station}.npz")["acc"].astype(np.float64); i = int(r.pick_idx)
    t = [time.perf_counter()]
    qc.pick_p(acc[0], max(i - 300, 0), i + 300); t.append(time.perf_counter())
    x = f4.features(*f4.prep(acc, i), sosfilt(f4.BP, acc[0] - acc[0].mean()), i, 4, r.dist_km); t.append(time.perf_counter())
    with torch.no_grad():
        mlp(torch.tensor([x], dtype=torch.float32)); t.append(time.perf_counter())
        cnn(torch.tensor(acc[None, :, i:i + 400], dtype=torch.float32), torch.zeros(1, 2)); t.append(time.perf_counter())
    rows.append(np.diff(t) * 1000)
d = pd.DataFrame(rows, columns=["pick", "features", "mlp", "cnn"])
d["pick+features+mlp"] = d.pick + d.features + d.mlp
d["pick+cnn"] = d.pick + d.cnn
print("milliseconds per record, 300 records, one CPU thread"); print(d.quantile([.5, .95]).round(2).to_string())
