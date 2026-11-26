#!/usr/bin/env python3
"""Baseline training entry point; delegates to the shared submission runner."""
from train_submission import main


if __name__ == "__main__":
    main(["--mode", "baseline", *__import__("sys").argv[1:]])
