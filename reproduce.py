from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parent

scripts = [
    "explore.py",
    "train.py",
    "gene_importance.py",
    "model_comparison.py"
]

for script in scripts:

    print("\n" + "=" * 60, flush=True)
    print(f"Running {script}", flush=True)
    print("=" * 60, flush=True)

    subprocess.run(
        [sys.executable, str(PROJECT / script)],
        cwd=PROJECT,
        check=True
    )

print("\nAll experiments completed successfully!")
print("Results are available in the results folder.")