from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def experiment_output_dirs(name: str):
    experiment_dir = OUTPUTS / name
    dirs = {
        kind: experiment_dir / kind
        for kind in ("models", "plots", "tables")
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs
