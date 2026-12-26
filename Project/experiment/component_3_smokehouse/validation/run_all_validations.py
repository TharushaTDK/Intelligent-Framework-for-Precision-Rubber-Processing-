"""Run every Component 3 validation step. After step 0 the three folders do not
depend on each other, so they run side by side; each folder keeps its order."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}


def run_folder(name):
    log = ""
    for script in sorted((ROOT / f"{name}_validation" / "scripts").glob("*.py")):
        done = subprocess.run([sys.executable, str(script)], env=ENV, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8")
        log += done.stdout
        if done.returncode:
            return log + f"\nFAILED: {script.name}\n", False
    return log, True


sys.stdout.reconfigure(encoding="utf-8")
subprocess.run([sys.executable, str(ROOT / "00_prepare_validation_inputs.py")], check=True, env=ENV)
with ThreadPoolExecutor(3) as pool:
    results = list(pool.map(run_folder, ("trend", "priority", "scenario")))
for log, _ in results:
    print(log)
if not all(ok for _, ok in results):
    raise SystemExit("A validation script failed. See the message above.")
print("All validation scripts finished. Read the *_final_summary.md files in the outputs folders.")
