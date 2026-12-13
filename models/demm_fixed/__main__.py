"""Reproduce the demm_fixed baseline on the packaged temporal splits."""

import sys

from experiment.run import main

if __name__ == "__main__":
    main(["baseline", "demm_fixed", *sys.argv[1:]])
