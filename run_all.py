"""Run full reproducible Spot Crypto ETF & 24/7 Microstructure pipeline."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    for script in ["scripts/02_econometrics.py", "scripts/03_make_figures.py", "scripts/04_ibit_options_did.py"]:
        print(f"=== Running {script} ===")
        subprocess.run([sys.executable, str(ROOT / script)], check=True)


if __name__ == "__main__":
    main()
