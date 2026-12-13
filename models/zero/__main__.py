"""Reproduce the zero baseline on the packaged temporal splits."""

import sys

from experiment.run import main

if __name__ == "__main__":
    main(["baseline", "zero", *sys.argv[1:]])
