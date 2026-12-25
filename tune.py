import pandas as pd
from sklearn.cluster import DBSCAN

df = pd.read_csv("data/train_2020.csv", low_memory=False)
df["time"] = pd.to_datetime(df["acq_datetime_utc"])
df["hours"] = (df["time"] - df["time"].min()).dt.total_seconds() / 3600
df["t_scaled"] = df["hours"] * 1000 / 24
X = df[["x", "y", "t_scaled"]].to_numpy()

false_total = (df["label"] == 0).sum()

for eps, ms in [(1000, 2), (1500, 5), (2000, 10)]:
    pred = DBSCAN(eps=eps, min_samples=ms, algorithm="kd_tree").fit_predict(X) != -1
    tp = (pred & (df["label"] == 1)).sum()
    fn = (~pred & (df["label"] == 1)).sum()
    removed = (~pred & (df["label"] == 0)).sum()
    print(eps, ms, "recall:", round(tp / (tp + fn) * 100, 2), "false alarms removed:", round(removed / false_total * 100, 1))