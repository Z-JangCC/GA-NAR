"""Run representation sensitivity and alignment analysis."""

from __future__ import annotations

import sys

from implicit_surrogate.pipeline.runner import main


if __name__ == "__main__":
    raise SystemExit(main(["analyze-representations", *sys.argv[1:]]))
