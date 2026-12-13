"""Reproduce the hurdle baseline on the packaged temporal splits."""

import sys

from experiment.run import main

if __name__ == "__main__":
    main(["baseline", "hurdle", *sys.argv[1:]])
