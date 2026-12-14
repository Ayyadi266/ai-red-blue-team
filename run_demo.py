#!/usr/bin/env python3
"""End-to-end demonstration entry point (section 9).

Runs the whole AI Red Team & Blue Team chain in one command and prints a summary.
All activity stays inside the isolated synthetic lab; SOAR responses are simulated.

Usage:
    python run_demo.py
"""
import sys
from pathlib import Path

# Make the src/ package importable without installation.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redblue.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
