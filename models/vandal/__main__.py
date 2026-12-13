"""Reproduce the vandal baseline on the packaged temporal splits."""

import sys

from experiment.run import main

if __name__ == "__main__":
    main(["baseline", "vandal", *sys.argv[1:]])
