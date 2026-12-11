from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

housing_path = ROOT / "datasets" / "housing.csv"
if housing_path.exists():
    housing = pd.read_csv(housing_path)
    housing = housing.dropna()
    housing_X = housing.drop(columns=["median_house_value"]).select_dtypes(include="number")
    housing_X = housing_X.to_numpy()
    housing_y = housing["median_house_value"].to_numpy() / 100000.0
else:
    housing_X, housing_y = make_regression(
        n_samples=5000, n_features=8, noise=0.25, random_state=42
    )
X_train, X_test, y_train, y_test = train_test_split(
    housing_X, housing_y, test_size=0.2, random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=40, early_stopping=True, random_state=42)
model.fit(X_train, y_train)
predicted = model.predict(X_test)
mae = mean_absolute_error(y_test, predicted)
r2 = r2_score(y_test, predicted)
joblib.dump({"model": model, "scaler": scaler}, OUT / "housing_ann.joblib")
pd.DataFrame([{
    "experiment": "California housing price prediction",
    "test_samples": len(y_test),
    "mean_absolute_error": mae,
    "r2_score": r2,
}]).to_csv(OUT / "housing_results.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(y_test, predicted, alpha=0.25, s=12)
low = min(float(np.min(y_test)), float(np.min(predicted)))
high = max(float(np.max(y_test)), float(np.max(predicted)))
ax.plot([low, high], [low, high], "r--")
ax.set_xlabel("Actual house value (hundreds of thousands)")
ax.set_ylabel("Predicted house value (hundreds of thousands)")
ax.set_title(f"Housing ANN (R²={r2:.4f})")
fig.tight_layout()
fig.savefig(OUT / "housing_predictions.png", dpi=150)
plt.close(fig)
print(f"Housing MAE: {mae:.4f}; R2: {r2:.4f}")
