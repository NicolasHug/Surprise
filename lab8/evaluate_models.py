from surprise import Dataset
from surprise import SVD
from surprise import NMF
from surprise.model_selection import cross_validate

data = Dataset.load_builtin("ml-100k", prompt=False)

print("Evaluating SVD")
cross_validate(
    SVD(random_state=42),
    data,
    measures=["RMSE", "MAE"],
    cv=3,
    verbose=True
)

print("Evaluating NMF")
cross_validate(
    NMF(random_state=42),
    data,
    measures=["RMSE", "MAE"],
    cv=3,
    verbose=True
)