"""Run the complete frozen pipeline."""

from __future__ import annotations

import sys

from implicit_surrogate.pipeline.runner import main


if __name__ == "__main__":
    raise SystemExit(main(["run-all", *sys.argv[1:]]))
