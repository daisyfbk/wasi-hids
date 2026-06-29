from tree_sitter import Language, Parser
import re
from pathlib import Path
import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Extract requirements from source code")
    parser.add_argument("--parent-dir", type=Path, help="Directory containing source code files")
    parser.add_argument("--output-file", type=Path, help="File to write extracted requirements to")
    return parser.parse_args()

def main():
    args = parse_args()
    base_dir = args.parent_dir


if __name__ == "__main__":
    main()
