# ANN Experiments

Offline implementation of five ANN experiments using locally stored datasets.

## Experiments

1. Handwritten Digit Recognition — MNIST
2. Email Spam Classification — SMS Spam Collection
3. House Price Prediction — California Housing
4. Multiclass Flower Classification — Iris
5. ANN Architecture and Hyperparameter Effects — Breast Cancer Wisconsin

## Setup

```powershell
py -m pip install -r requirements.txt
```

## Run

```powershell
python experiments/download_datasets.py
python experiments/experiment_1_mnist.py
python experiments/experiment_2_sms_spam.py
python experiments/experiment_3_housing.py
python experiments/experiment_4_iris.py
python experiments/experiment_5_breast_cancer.py
```

To create the PDF report with aims, sample records, source code, plots, and results:

```powershell
python experiments/generate_report.py
```

Generated datasets are stored in `datasets/`, trained models, plots, result tables, and the PDF
report in `outputs/`.
