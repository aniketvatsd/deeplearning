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

Generated trained models and plots in `outputs/`.
