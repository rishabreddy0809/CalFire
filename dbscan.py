import pandas as pd 
from sklearn.cluster import DBSCAN


df = pd.read_csv("data/test_2021.csv")
print(df.shape)
print(df.columns)
print(df.head())

df["time"] = pd.to_datetime(df["acq_datetime_utc"])
start = df["time"].min()
df["hours"] = (df["time"] - start).dt.total_seconds() / 3600
print(df["hours"].min(), df["hours"].max())
df["t_scaled"] = df["hours"] * 1000 / 24
print(df["t_scaled"].max())
X = df[["x", "y", "t_scaled"]].to_numpy()
model = DBSCAN(eps=1000, min_samples=2, algorithm="kd_tree")
df["cluster"] = model.fit_predict(X)

noise = (df["cluster"] == -1).sum()
clusters = df["cluster"].max() + 1
print("clusters:", clusters)
print("noise points:", noise)

df["pred"] = (df["cluster"] != -1).astype(int)

tp = ((df["pred"] == 1) & (df["label"] == 1)).sum()
fp = ((df["pred"] == 1) & (df["label"] == 0)).sum()
fn = ((df["pred"] == 0) & (df["label"] == 1)).sum()

precision = tp / (tp + fp)
recall = tp / (tp + fn)
print("precision:", round(precision * 100, 2))
print("recall:", round(recall * 100, 2))