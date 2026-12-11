import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
scripts = [
    "download_datasets.py",
    "experiment_2_sms_spam.py",
    "experiment_4_iris.py",
    "experiment_5_breast_cancer.py",
    "experiment_3_housing.py",
    "experiment_1_mnist.py",
    "generate_report.py",
]

for script in scripts:
    print(f"\n=== Running {script} ===", flush=True)
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=str(ROOT.parent))
    if result.returncode != 0:
        raise SystemExit(result.returncode)
