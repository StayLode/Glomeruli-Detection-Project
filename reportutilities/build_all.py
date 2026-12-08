"""Regenerate every report figure and optionally copy them into the LaTeX report.

    python reportutilities/build_all.py [--report-dir /path/to/report]

Requires the raw WSIs/XML in glomeruli_grading/ and the run artifacts in runs/.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["pipeline_overview.py", "wsi_overview.py", "cluster_profiles.py", "rim_proxy.py", "cluster_examples.py",
           "cascade_matched_examples.py"]
REPORT_FIGURES = [
    "pipeline_overview.png",
    "wsi_test_overview.png",
    "cluster_k6_profiles.png",
    "rim_proxy.png",
    "cluster_k6_examples.png",
    "cascade_matched_example.png",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path, help="LaTeX report root; figures are copied to <report-dir>/figure/")
    args = parser.parse_args()
    for script in SCRIPTS:
        subprocess.run([sys.executable, str(HERE / script)], cwd=HERE, check=True)
    if args.report_dir:
        destination = args.report_dir / "figure"
        destination.mkdir(parents=True, exist_ok=True)
        for name in REPORT_FIGURES:
            shutil.copy2(HERE / "figures" / name, destination / name)
            print(f"copied {name} -> {destination}")


if __name__ == "__main__":
    main()
