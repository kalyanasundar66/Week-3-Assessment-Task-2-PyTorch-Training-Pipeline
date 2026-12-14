
"""
Main Execution File
Week 3 - Task 2
"""

import subprocess
import sys

scripts = [
    "train.py",
    "evaluate.py",
    "compare_models.py"
]

print("=" * 50)
print("PYTORCH TRAINING PIPELINE")
print("=" * 50)

for script in scripts:

    print(f"\nRUNNING: {script}")
    print("-" * 50)

    result = subprocess.run(
        [sys.executable, script]
    )

    if result.returncode != 0:
        print(f"\nError executing {script}")
        sys.exit(result.returncode)

    print(f"\n{script} completed successfully!")

print("\n" + "=" * 50)
print("ALL PROJECT TASKS COMPLETED SUCCESSFULLY")
print("=" * 50)
