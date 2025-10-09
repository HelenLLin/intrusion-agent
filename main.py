#!/usr/bin/env python3
"""
Intrusion Detection Agent - Main Entry Point
"""

import sys
import os
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def main():
    """Main entry point for the intrusion detection agent"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Intrusion Detection Agent")
    parser.add_argument("command", choices=["train", "dashboard"], 
                       help="Command to run: 'train' or 'dashboard'")
    
    args = parser.parse_args()
    
    if args.command == "train":
        print("Starting model training...")
        from src.utils.train_model import train_model
        train_model()
        
    elif args.command == "dashboard":
        print("Starting Streamlit dashboard...")
        import subprocess
        dashboard_path = Path(__file__).parent / "src" / "dashboard" / "dashboard.py"
        subprocess.run(["streamlit", "run", str(dashboard_path), "--server.port", "8501"])

if __name__ == "__main__":
    main()
