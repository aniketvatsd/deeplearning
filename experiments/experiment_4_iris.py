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


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=300, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
joblib.dump({"model": model, "scaler": scaler}, OUT / "iris_ann.joblib")
pd.DataFrame([{
    "experiment": "Iris flower classification",
    "test_samples": len(y_test),
    "accuracy": accuracy,
}]).to_csv(OUT / "iris_results.csv", index=False)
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
fig.savefig(OUT / "iris_confusion_matrix.png", dpi=150)
plt.close(fig)
print(f"Iris accuracy: {accuracy:.4f}")
