"""Run the entire pipeline end to end:

    python run_pipeline.py

Steps: data audit -> CV model comparison + training -> held-out evaluation
+ figures -> candidate scoring.
"""

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
STEPS = ["data.py", "train.py", "evaluate.py", "score_candidates.py"]

for step in STEPS:
    print(f"\n{'=' * 60}\n>> {step}\n{'=' * 60}")
    result = subprocess.run([sys.executable, str(SRC / step)], cwd=SRC)
    if result.returncode != 0:
        sys.exit(f"Pipeline failed at {step}")

print("\nPipeline complete. See results/, figures/, models/.")
