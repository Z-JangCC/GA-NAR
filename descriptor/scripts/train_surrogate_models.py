"""Run the gated surrogate-training stage for both benchmarks."""

from __future__ import annotations

import sys

from implicit_surrogate.pipeline.runner import main


if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
