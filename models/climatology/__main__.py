"""Reproduce the climatology baseline on the packaged temporal splits."""

import sys

from experiment.run import main

if __name__ == "__main__":
    main(["baseline", "climatology", *sys.argv[1:]])
