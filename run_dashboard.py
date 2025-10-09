#!/usr/bin/env python3
"""
Run the Streamlit Dashboard
"""

import subprocess
import sys
from pathlib import Path

def main():
    dashboard_path = Path(__file__).parent / "src" / "dashboard" / "dashboard.py"
    subprocess.run(["streamlit", "run", str(dashboard_path), "--server.port", "8501"])

if __name__ == "__main__":
    main()
