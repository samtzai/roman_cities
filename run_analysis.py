#!/usr/bin/env python3
"""
Runner script for Roman Cities analysis.
Runs comparative analysis with baseline and enhanced configurations.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.fit_model import run_comparative_analysis

if __name__ == "__main__":
    print("Running Roman Cities Comparative Analysis...")
    print("=" * 50)

    reports = run_comparative_analysis()

    print("\nAnalysis Summary:")
    print("=" * 50)
    for key, path in reports.items():
        if isinstance(path, dict):
            for subkey, subpath in path.items():
                if subpath:
                    print(f"  {key}/{subkey}: {subpath}")
        elif path:
            print(f"  {key}: {path}")

    print("\nDone!")
