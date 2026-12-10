import pandas as pd
from surprise import Dataset
from surprise import Reader
from surprise import SVD
from surprise import NMF
from surprise import accuracy

# Download/load MovieLens first
Dataset.load_builtin("ml-100k", prompt=False)

# Read MovieLens ratings with timestamps
ratings_file = "/home/runner/.surprise_data/ml-100k/ml-100k/u.data"

df = pd.read_csv(
    ratings_file,
    sep="\t",
    names=["uid", "iid", "rating", "timestamp"]
)

# Chronological order
df = df.sort_values("timestamp")

# Oldest 80% → train
# Newest 20% → test
split_index = int(len(df) * 0.8)

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

reader = Reader(rating_scale=(1, 5))

train_data = Dataset.load_from_df(
    train_df[["uid", "iid", "rating"]],
    reader
)

trainset = train_data.build_full_trainset()

testset = [
    (str(row.uid), str(row.iid), float(row.rating))
    for _, row in test_df.iterrows()
]

print("=== CHRONOLOGICAL SPLIT ===")

# SVD
svd = SVD(random_state=42)
svd.fit(trainset)

svd_predictions = svd.test(testset)

print("SVD")
accuracy.rmse(svd_predictions)
accuracy.mae(svd_predictions)

# NMF
nmf = NMF(random_state=42)
nmf.fit(trainset)

nmf_predictions = nmf.test(testset)

print("NMF")
accuracy.rmse(nmf_predictions)
accuracy.mae(nmf_predictions)