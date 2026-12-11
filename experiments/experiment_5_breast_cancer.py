from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from output_paths import experiment_output_dirs


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIRS = experiment_output_dirs("breast_cancer")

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

configurations = [
    {
        "name": "underfit_candidate",
        "hidden_layers": (2,),
        "learning_rate": 0.0001,
        "batch_size": 32,
        "epochs": 5,
        "dropout": 0.0,
    },
    {
        "name": "single_layer",
        "hidden_layers": (16,),
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 80,
        "dropout": 0.0,
    },
    {
        "name": "deep_network",
        "hidden_layers": (64, 32),
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 80,
        "dropout": 0.0,
    },
    {
        "name": "dropout_regularized",
        "hidden_layers": (64, 32),
        "learning_rate": 0.0005,
        "batch_size": 16,
        "epochs": 80,
        "dropout": 0.3,
    },
    {
        "name": "high_capacity_no_dropout",
        "hidden_layers": (128, 64),
        "learning_rate": 0.003,
        "batch_size": 8,
        "epochs": 200,
        "dropout": 0.0,
    },
]

histories = {}
models = {}
rows = []
for config in configurations:
    tf.keras.utils.set_random_seed(42)
    layers = [Input(shape=(X_train.shape[1],))]
    for units in config["hidden_layers"]:
        layers.append(Dense(units, activation="relu"))
        if config["dropout"]:
            layers.append(Dropout(config["dropout"]))
    layers.append(Dense(1, activation="sigmoid"))

    model = Sequential(layers, name=config["name"])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=config["epochs"],
        batch_size=config["batch_size"],
        verbose=0,
        shuffle=True,
    )
    histories[config["name"]] = history.history
    models[config["name"]] = model

    losses = history.history["val_loss"]
    best_epoch = int(np.argmin(losses))
    best_val_loss = float(losses[best_epoch])
    best_val_accuracy = float(max(history.history["val_accuracy"]))
    train_accuracy = float(history.history["accuracy"][-1])
    validation_accuracy = float(history.history["val_accuracy"][best_epoch])
    train_accuracy_at_best = float(history.history["accuracy"][best_epoch])
    generalization_gap = train_accuracy_at_best - validation_accuracy
    if train_accuracy < 0.80 and best_val_accuracy < 0.80:
        diagnosis = "Underfitting"
    elif generalization_gap > 0.10 and losses[-1] > best_val_loss * 1.15:
        diagnosis = "Possible overfitting"
    elif generalization_gap > 0.10:
        diagnosis = "Large train-validation gap"
    else:
        diagnosis = "No strong over/underfitting signal"

    test_probability = model.predict(X_test, verbose=0).ravel()
    test_prediction = (test_probability >= 0.5).astype(int)
    rows.append(
        {
            "configuration": config["name"],
            "hidden_layers": str(config["hidden_layers"]),
            "learning_rate": config["learning_rate"],
            "batch_size": config["batch_size"],
            "epochs": config["epochs"],
            "dropout_rate": config["dropout"],
            "best_epoch_by_validation_loss": best_epoch + 1,
            "train_accuracy": train_accuracy,
            "best_validation_accuracy": best_val_accuracy,
            "test_accuracy": accuracy_score(y_test, test_prediction),
            "final_train_loss": float(history.history["loss"][-1]),
            "best_validation_loss": best_val_loss,
            "train_validation_accuracy_gap": generalization_gap,
            "fit_diagnosis": diagnosis,
        }
    )

results = pd.DataFrame(rows)
results.to_csv(OUTPUT_DIRS["tables"] / "breast_cancer_results.csv", index=False)
best_config_name = (
    results.sort_values(
        ["best_validation_accuracy", "best_validation_loss"],
        ascending=[False, True],
    )
    .iloc[0]["configuration"]
)
best_model = models[best_config_name]
best_probability = best_model.predict(X_test, verbose=0).ravel()
best_prediction = (best_probability >= 0.5).astype(int)
pd.DataFrame(
    {
        "actual_label": np.where(y_test == 1, "benign", "malignant"),
        "predicted_label": np.where(best_prediction == 1, "benign", "malignant"),
        "malignant_probability": 1.0 - best_probability,
    }
).to_csv(OUTPUT_DIRS["tables"] / "breast_cancer_predictions.csv", index=False)

sample_rows = []
for target, label in ((1, "benign"), (0, "malignant")):
    test_position = next(index for index, value in enumerate(y_test) if value == target)
    predicted = int(best_prediction[test_position])
    sample_rows.append(
        {
            "sample_index": int(test_indices[test_position]),
            "actual_label": label,
            "predicted_label": "benign" if predicted == 1 else "malignant",
            "correct": predicted == target,
        }
    )
pd.DataFrame(sample_rows).to_csv(
    OUTPUT_DIRS["tables"] / "breast_cancer_sample_classifications.csv", index=False
)
best_model.save(OUTPUT_DIRS["models"] / "breast_cancer_ann.keras")
joblib.dump(scaler, OUTPUT_DIRS["models"] / "breast_cancer_scaler.joblib")

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
for ax, config in zip(axes.flat, configurations):
    history = histories[config["name"]]
    epochs = np.arange(1, len(history["loss"]) + 1)
    ax.plot(epochs, history["loss"], label="Training loss")
    ax.plot(epochs, history["val_loss"], label="Validation loss")
    ax.set_title(config["name"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary cross-entropy")
    ax.legend(fontsize=8)
for ax in axes.flat[len(configurations):]:
    ax.set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT_DIRS["plots"] / "breast_cancer_learning_curves.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
for ax, config in zip(axes.flat, configurations):
    history = histories[config["name"]]
    epochs = np.arange(1, len(history["accuracy"]) + 1)
    ax.plot(epochs, history["accuracy"], label="Training accuracy")
    ax.plot(epochs, history["val_accuracy"], label="Validation accuracy")
    ax.set_title(config["name"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend(fontsize=8)
for ax in axes.flat[len(configurations):]:
    ax.set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT_DIRS["plots"] / "breast_cancer_accuracy_curves.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4))
sns.barplot(
    data=results,
    x="configuration",
    y="test_accuracy",
    hue="configuration",
    legend=False,
    ax=ax,
)
ax.set_ylim(0, 1)
ax.set_ylabel("Test accuracy")
ax.set_xlabel("ANN configuration")
ax.set_title("Breast Cancer ANN: hyperparameter comparison")
fig.tight_layout()
fig.savefig(OUTPUT_DIRS["plots"] / "breast_cancer_comparison.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
    confusion_matrix(y_test, best_prediction, labels=[0, 1]),
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=["Malignant", "Benign"],
    yticklabels=["Malignant", "Benign"],
    ax=ax,
)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Best validation model: {best_config_name}")
fig.tight_layout()
fig.savefig(OUTPUT_DIRS["plots"] / "breast_cancer_confusion_matrix.png", dpi=150)
plt.close(fig)

print(results.to_string(index=False))
