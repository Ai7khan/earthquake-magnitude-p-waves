"""Step 1: count catalog events that have a Kandilli accelerometer within 150 km. No waveforms downloaded."""
import numpy as np, pandas as pd

MAX_KM = 150
cat = pd.read_csv("data/afad_data.csv")
cat["t"] = pd.to_datetime(cat.Date, format="%d.%m.%Y %H:%M:%S")
cat["Type"] = cat.Type.str.lower()  # Mw/MW and ML/Ml are the same scales

ch = pd.read_csv("data/ko_channels.txt", sep="|")
ch.columns = [c.lstrip("#") for c in ch.columns]
ch = ch[ch.Channel == "HNZ"].copy()  # one row per station epoch is enough for location + operating period
ch["s"] = pd.to_datetime(ch.StartTime)
ch["e"] = pd.to_datetime(ch.EndTime).fillna(pd.Timestamp("2100-01-01"))


def km(lat1, lon1, lat2, lon2):  # haversine
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


rows = []
for ev in cat.itertuples():
    live = ch[(ch.s <= ev.t) & (ch.e >= ev.t)]
    d = km(ev.Latitude, ev.Longitude, live.Latitude.values, live.Longitude.values)
    for sta, dist in zip(live.Station.values, d):
        if dist <= MAX_KM:
            rows.append((ev.EventID, ev.t, ev.Magnitude, ev.Type, sta, dist))
pairs = pd.DataFrame(rows, columns=["EventID", "t", "M", "Type", "station", "dist_km"])
pairs.to_csv("data/pairs.csv", index=False)

split = lambda t: np.where(t < "2021-01-01", "train", np.where(t < "2022-01-01", "val", "test"))
cat["split"] = split(cat.t)
pairs["split"] = split(pairs.t)
pairs["bin"] = pd.cut(pairs.M, [3.4, 4, 4.5, 5, 6, 7, 9], labels=["3.5-4", "4-4.5", "4.5-5", "5-6", "6-7", "7+"])
cat["bin"] = pd.cut(cat.Magnitude, [3.4, 4, 4.5, 5, 6, 7, 9], labels=["3.5-4", "4-4.5", "4.5-5", "5-6", "6-7", "7+"])

print(f"stations (HNZ epochs): {len(ch)}, unique stations: {ch.Station.nunique()}")
print(f"catalog events: {len(cat)}; with >=1 station within {MAX_KM} km: {pairs.EventID.nunique()}; event-station records: {len(pairs)}")
ev_with = pairs.groupby("EventID").size()
print("records per covered event: median %d, max %d" % (ev_with.median(), ev_with.max()))
print("\nEVENTS in catalog / covered, RECORDS, by split:")
t = pd.DataFrame({"events": cat.groupby("split").size(),
                  "covered": pairs.groupby("split").EventID.nunique(),
                  "records": pairs.groupby("split").size()}).reindex(["train", "val", "test"])
print(t)
print("\ncovered events / records by magnitude bin and split:")
print(pd.crosstab(pairs["bin"], pairs.split, values=pairs.EventID, aggfunc="nunique").reindex(columns=["train", "val", "test"]).fillna(0).astype(int))
print(pd.crosstab(pairs["bin"], pairs.split).reindex(columns=["train", "val", "test"]))
print("\nmagnitude type of covered events:", pairs.drop_duplicates("EventID").Type.value_counts().to_dict())
big = pairs[pairs.M >= 6].groupby(["EventID", "M"]).size().reset_index(name="records")
print("\nM>=6 events with coverage:\n", big.to_string(index=False))
print("M>=6 events in catalog with NO station <=150 km:", int((cat.Magnitude >= 6).sum() - big.EventID.nunique()))
