from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "datasets" / "sms_spam.tsv"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA, sep="\t", header=None, names=["label", "text"])
y = (df["label"] == "spam").astype(int)
X = TfidfVectorizer(stop_words="english", max_features=3000).fit_transform(df["text"]).toarray()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=20, early_stopping=True, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
joblib.dump(model, OUT / "sms_spam_ann.joblib")
pd.DataFrame([{
    "experiment": "SMS spam classification",
    "test_samples": len(y_test),
    "accuracy": accuracy,
}]).to_csv(OUT / "sms_spam_results.csv", index=False)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
    pd.crosstab(
        pd.Series(y_test, name="Actual"),
        pd.Series(y_pred, name="Predicted"),
    ),
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=ax,
)
ax.set_title(f"SMS Spam ANN (accuracy={accuracy:.4f})")
fig.tight_layout()
fig.savefig(OUT / "sms_spam_confusion_matrix.png", dpi=150)
plt.close(fig)
print(f"SMS spam accuracy: {accuracy:.4f}")
