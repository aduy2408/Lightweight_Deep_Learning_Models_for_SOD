#!/usr/bin/env python3
"""Augmentation training entry point; delegates to the shared submission runner."""
from train_submission import main


if __name__ == "__main__":
    main(["--mode", "augmentation", *__import__("sys").argv[1:]])
