#!/usr/bin/env python3
"""FTSC training entry point using the upstream FTSC model YAML and MuSGD."""
from train_submission import main


if __name__ == "__main__":
    main(["--mode", "ftsc", *__import__("sys").argv[1:]])
