#!/usr/bin/env python3
"""Run all Team AXWING Pre-Official-AirSim verification scripts deterministically."""

import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

for script in [
    "verify_geometry.py",
    "sim01_localization_eskf.py",
    "sim02_window_tri_modal.py",
]:
    print(f"\n==================== {script} ====================")
    res = subprocess.run([sys.executable, str(SCRIPTS_DIR / script)], check=True)
print("\n[ALL DONE] Pre-Official-AirSim verification complete.")
