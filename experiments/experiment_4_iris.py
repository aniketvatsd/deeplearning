from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from output_paths import experiment_output_dirs


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRS = experiment_output_dirs("iris")

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    solver="adam",
    max_iter=300,
    random_state=42,
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
predicted_species = iris.target_names[y_pred]
actual_species = iris.target_names[y_test]
joblib.dump({"model": model, "scaler": scaler}, OUTPUT_DIRS["models"] / "iris_ann.joblib")
pd.DataFrame({
    "actual_species": actual_species,
    "predicted_species": predicted_species,
}).to_csv(OUTPUT_DIRS["tables"] / "iris_predictions.csv", index=False)
pd.DataFrame([{
    "experiment": "Iris flower classification",
    "test_samples": len(y_test),
    "accuracy": accuracy,
    "hidden_layers": "16,8",
    "hidden_activation": "ReLU",
    "output_activation": "Softmax (multiclass)",
    "loss": "Categorical cross-entropy (scikit-learn log loss)",
    "target_encoding": "One-hot encoded internally by MLPClassifier",
    "optimizer": "Adam",
}]).to_csv(OUTPUT_DIRS["tables"] / "iris_results.csv", index=False)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
    pd.crosstab(
        pd.Series(y_test, name="Actual"),
        pd.Series(y_pred, name="Predicted"),
    ).reindex(index=range(3), columns=range(3), fill_value=0),
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names,
    ax=ax,
)
ax.set_title(f"Iris ANN (accuracy={accuracy:.4f})")
fig.tight_layout()
fig.savefig(OUTPUT_DIRS["plots"] / "iris_confusion_matrix.png", dpi=150)
plt.close(fig)
print(f"Iris accuracy: {accuracy:.4f}")
