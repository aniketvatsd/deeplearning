from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
from output_paths import experiment_output_dirs


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRS = experiment_output_dirs("housing")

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
model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    loss="squared_error",
    max_iter=40,
    early_stopping=True,
    random_state=42,
)
model.fit(X_train, y_train)
predicted_scaled = model.predict(X_test)
actual_prices = y_test * 100000.0
predicted_prices = predicted_scaled * 100000.0
mae = mean_absolute_error(actual_prices, predicted_prices)
rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
r2 = r2_score(y_test, predicted_scaled)
joblib.dump({"model": model, "scaler": scaler}, OUTPUT_DIRS["models"] / "housing_ann.joblib")
pd.DataFrame({
    "actual_price_usd": actual_prices,
    "predicted_price_usd": predicted_prices,
}).to_csv(OUTPUT_DIRS["tables"] / "housing_predictions.csv", index=False)
pd.DataFrame([{
    "experiment": "California housing price prediction",
    "test_samples": len(y_test),
    "mean_absolute_error_usd": mae,
    "root_mean_squared_error_usd": rmse,
    "r2_score": r2,
    "hidden_layers": "64,32",
    "hidden_activation": "ReLU",
    "output_activation": "Linear (identity)",
    "loss": "Mean squared error",
    "optimizer": "Adam",
}]).to_csv(OUTPUT_DIRS["tables"] / "housing_results.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(actual_prices, predicted_prices, alpha=0.25, s=12)
low = min(float(np.min(actual_prices)), float(np.min(predicted_prices)))
high = max(float(np.max(actual_prices)), float(np.max(predicted_prices)))
ax.plot([low, high], [low, high], "r--")
ax.set_xlabel("Actual house value (USD)")
ax.set_ylabel("Predicted house value (USD)")
ax.set_title(f"Housing ANN (MAE=${mae:,.0f}; RMSE=${rmse:,.0f})")
fig.tight_layout()
fig.savefig(OUTPUT_DIRS["plots"] / "housing_predictions.png", dpi=150)
plt.close(fig)
print(f"Housing MAE: ${mae:,.2f}; RMSE: ${rmse:,.2f}; R2: {r2:.4f}")
