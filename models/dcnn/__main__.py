"""Reproduce the dcnn baseline on the packaged temporal splits."""

import sys

from experiment.run import main

if __name__ == "__main__":
    main(["baseline", "dcnn", *sys.argv[1:]])
