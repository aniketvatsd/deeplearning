from pathlib import Path
import urllib.request
import pandas as pd
from sklearn.datasets import load_iris, load_breast_cancer


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
DATASETS.mkdir(parents=True, exist_ok=True)

files = {
    "sms_spam.tsv": "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
}

for name, url in files.items():
    destination = DATASETS / name
    if not destination.exists():
        urllib.request.urlretrieve(url, destination)
        print(f"Downloaded {name}")

iris = load_iris(as_frame=True)
iris.frame.to_csv(DATASETS / "iris.csv", index=False)

cancer = load_breast_cancer(as_frame=True)
cancer.frame.to_csv(DATASETS / "breast_cancer.csv", index=False)

try:
    from keras.datasets import mnist
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    import numpy as np
    np.savez_compressed(
        DATASETS / "mnist.npz",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    print("Prepared mnist.npz")
except Exception as error:
    print(f"MNIST preparation skipped: {error.__class__.__name__}")
