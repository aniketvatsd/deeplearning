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
python experiments/run_all.py
```

The runner downloads/prepares required datasets, executes all five experiments, and generates
the PDF report with aims, sample records, source code, plots, metrics, and predictions.
To regenerate only the report after running the experiments:

```powershell
python experiments/generate_report.py
```

Generated datasets are stored in `datasets/`. Outputs are grouped by experiment, with each
experiment containing `models/`, `plots/`, and `tables/` folders. Dataset sample images remain
in `outputs/dataset_samples/`, and the PDF report is saved in `outputs/reports/`.
