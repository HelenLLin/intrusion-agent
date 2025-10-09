#!/usr/bin/env python3
"""
Run Model Training
"""

import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from utils.train_model import train_model

if __name__ == "__main__":
    train_model()
