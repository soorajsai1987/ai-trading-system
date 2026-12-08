"""
Streamlit dashboard launcher script for the AI Trading Intelligence System.

Verifies the Streamlit runtime environment, verifies dashboard entry file,
and launches the interactive web dashboard.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path


def is_streamlit_installed() -> bool:
    """Check whether Streamlit is installed in the active Python environment."""
    return importlib.util.find_spec("streamlit") is not None or shutil.which("streamlit") is not None


def main() -> None:
    """Launch the Streamlit dashboard or display installation guidance."""
    project_root = Path(__file__).resolve().parent
    dashboard_file = project_root / "dashboard" / "app.py"

    print("===================================================================")
    print("      AI TRADING INTELLIGENCE SYSTEM -- DASHBOARD LAUNCHER        ")
    print("===================================================================")

    if not is_streamlit_installed():
        print("\n[ERROR] Streamlit is not installed in the current Python environment.")
        print("Please install Streamlit using:")
        print("    pip install streamlit plotly\n")
        print("Or install all project dependencies with:")
        print("    pip install -r requirements.txt\n")
        sys.exit(1)

    if not dashboard_file.exists():
        print(f"\n[WARNING] Dashboard entry point not found at: {dashboard_file}")
        print("Creating dashboard directory if needed...")
        dashboard_file.parent.mkdir(parents=True, exist_ok=True)
        print(f"Please ensure {dashboard_file} is implemented before launching.")

    # Build command: python -m streamlit run dashboard/app.py [args]
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(dashboard_file),
        "--browser.gatherUsageStats",
        "false",
        *sys.argv[1:],
    ]

    print(f"Starting Streamlit dashboard from: {dashboard_file}")
    print(f"Command: {' '.join(cmd)}")
    print("Press Ctrl+C to stop the dashboard server.\n")

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nDashboard stopped by user.")
    except subprocess.CalledProcessError as exc:
        print(f"\n[ERROR] Streamlit exited with return code {exc.returncode}")
        sys.exit(exc.returncode)


if __name__ == "__main__":
    main()
