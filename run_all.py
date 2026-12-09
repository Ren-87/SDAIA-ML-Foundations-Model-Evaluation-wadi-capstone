"""يشغّل كل المراحل بالترتيب. الاستخدام:  python run_all.py   (من جذر المشروع، والبيئة مفعّلة)"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for script in ["01_framing_baselines", "02_leakage_audit", "03_models_cv",
               "04_threshold_errors", "05_comparison", "06_final_test"]:
    print(f"\n===== {script} =====", flush=True)
    r = subprocess.run([sys.executable, str(ROOT / "src" / f"{script}.py")], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"{script} failed")
print("\nAll steps finished.")
