from surprise import Dataset
from surprise import SVD
from surprise import NMF
from surprise.model_selection import train_test_split
from surprise import accuracy

# MovieLens 100K
data = Dataset.load_builtin("ml-100k", prompt=False)

# RANDOM SPLIT
trainset, testset = train_test_split(
    data,
    test_size=0.2,
    random_state=42
)

print("=== RANDOM SPLIT ===")

svd = SVD(random_state=42)
svd.fit(trainset)
svd_predictions = svd.test(testset)

print("SVD")
accuracy.rmse(svd_predictions)
accuracy.mae(svd_predictions)

nmf = NMF(random_state=42)
nmf.fit(trainset)
nmf_predictions = nmf.test(testset)

print("NMF")
accuracy.rmse(nmf_predictions)
accuracy.mae(nmf_predictions)

print("\n=== CHRONOLOGICAL SPLIT (SIMULATED) ===")
print("To be implemented in next step")