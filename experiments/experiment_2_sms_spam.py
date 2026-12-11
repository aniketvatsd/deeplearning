from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from output_paths import experiment_output_dirs


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "sms_spam.tsv"
OUTPUT_DIRS = experiment_output_dirs("sms_spam")

df = pd.read_csv(DATA, sep="\t", header=None, names=["label", "text"])
y = (df["label"] == "spam").astype(int)
text_train, text_test, y_train, y_test = train_test_split(
    df["text"], y, test_size=0.2, random_state=42, stratify=y
)
vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
X_train = vectorizer.fit_transform(text_train)
X_test = vectorizer.transform(text_test)
model = MLPClassifier(
    hidden_layer_sizes=(32,),
    activation="relu",
    solver="adam",
    max_iter=20,
    early_stopping=True,
    random_state=42,
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label=1)
recall = recall_score(y_test, y_pred, pos_label=1)
probability = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
joblib.dump(
    {"model": model, "vectorizer": vectorizer},
    OUTPUT_DIRS["models"] / "sms_spam_ann.joblib",
)
pd.DataFrame({
    "actual_label": y_test.map({0: "ham", 1: "spam"}).to_numpy(),
    "predicted_label": pd.Series(y_pred, index=y_test.index).map({0: "ham", 1: "spam"}).to_numpy(),
    "spam_probability": probability,
}).to_csv(OUTPUT_DIRS["tables"] / "sms_spam_predictions.csv", index=False)
pd.DataFrame([{
    "experiment": "SMS spam classification",
    "test_samples": len(y_test),
    "accuracy": accuracy,
    "precision_spam": precision,
    "recall_spam": recall,
    "hidden_activation": "ReLU",
    "output_activation": "Sigmoid (binary logistic)",
    "optimizer": "Adam",
    "training": "Backpropagation",
}]).to_csv(OUTPUT_DIRS["tables"] / "sms_spam_results.csv", index=False)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
    confusion_matrix(y_test, y_pred, labels=[0, 1]),
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=ax,
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"],
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"SMS Spam ANN (accuracy={accuracy:.4f})")
fig.tight_layout()
fig.savefig(OUTPUT_DIRS["plots"] / "sms_spam_confusion_matrix.png", dpi=150)
plt.close(fig)
print(f"SMS spam accuracy: {accuracy:.4f}")
