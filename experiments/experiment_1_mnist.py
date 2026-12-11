from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
from output_paths import experiment_output_dirs


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRS = experiment_output_dirs("mnist")

mnist_path = ROOT / "datasets" / "mnist.npz"
if mnist_path.exists():
    mnist = np.load(mnist_path)
    X = np.concatenate((mnist["x_train"], mnist["x_test"]), axis=0)[:7000].reshape(7000, -1)
    y = np.concatenate((mnist["y_train"], mnist["y_test"]), axis=0)[:7000]
else:
    digits = load_digits()
    X, y = digits.data, digits.target
X = X / 255.0
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = MLPClassifier(
    hidden_layer_sizes=(64,),
    activation="relu",
    solver="adam",
    max_iter=20,
    early_stopping=True,
    random_state=42,
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
joblib.dump(model, OUTPUT_DIRS["models"] / "mnist_ann.joblib")
pd.DataFrame({"actual_digit": y_test, "predicted_digit": y_pred}).to_csv(
    OUTPUT_DIRS["tables"] / "mnist_predictions.csv", index=False
)
pd.DataFrame([{
    "experiment": "MNIST handwritten digit recognition",
    "test_samples": len(y_test),
    "accuracy": accuracy,
    "input_units": X.shape[1],
    "hidden_layers": "64",
    "hidden_activation": "ReLU",
    "output_units": len(np.unique(y)),
    "output_activation": "Softmax (multiclass)",
    "loss": "Categorical cross-entropy (scikit-learn log loss)",
    "optimizer": "Adam",
    "training": "Backpropagation",
}]).to_csv(OUTPUT_DIRS["tables"] / "mnist_results.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    confusion_matrix(y_test, y_pred, labels=np.arange(10)),
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=ax,
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"MNIST ANN (accuracy={accuracy:.4f})")
fig.tight_layout()
fig.savefig(OUTPUT_DIRS["plots"] / "mnist_confusion_matrix.png", dpi=150)
print(f"MNIST accuracy: {accuracy:.4f}")
