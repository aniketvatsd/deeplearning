from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

data = load_breast_cancer()
X_train, X_test, y_train, y_test, _, test_indices = train_test_split(
    data.data,
    data.target,
    np.arange(len(data.target)),
    test_size=0.2,
    random_state=42,
    stratify=data.target,
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

configs = [
    ("small_relu", (16,), "relu"),
    ("medium_relu", (32, 16), "relu"),
    ("medium_tanh", (32, 16), "tanh"),
]
rows = []
best_model = None
best_accuracy = -1.0
for name, hidden, activation in configs:
    model = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation=activation,
        max_iter=300,
        early_stopping=True,
        random_state=42,
    )
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    rows.append({"configuration": name, "accuracy": accuracy})
    if accuracy > best_accuracy:
        best_model = model
        best_accuracy = accuracy

results = pd.DataFrame(rows)
results.to_csv(OUT / "breast_cancer_results.csv", index=False)
sample_rows = []
for target, label in ((1, "benign"), (0, "malignant")):
    test_position = next(index for index, value in enumerate(y_test) if value == target)
    predicted = int(best_model.predict(X_test[test_position : test_position + 1])[0])
    sample_rows.append({
        "sample_index": int(test_indices[test_position]),
        "actual_label": label,
        "predicted_label": "benign" if predicted == 1 else "malignant",
        "correct": predicted == target,
    })
pd.DataFrame(sample_rows).to_csv(
    OUT / "breast_cancer_sample_classifications.csv", index=False
)
joblib.dump(
    {"model": best_model, "scaler": scaler, "configurations": rows},
    OUT / "breast_cancer_ann.joblib",
)
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(data=results, x="configuration", y="accuracy", hue="configuration", legend=False, ax=ax)
ax.set_ylim(0, 1)
ax.set_ylabel("Test accuracy")
ax.set_xlabel("ANN configuration")
ax.set_title("Breast Cancer ANN: architecture and activation comparison")
fig.tight_layout()
fig.savefig(OUT / "breast_cancer_comparison.png", dpi=150)
plt.close(fig)
print(results.to_string(index=False))
