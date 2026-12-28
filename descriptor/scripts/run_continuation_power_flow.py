"""Run continuation-power-flow stress evaluation."""

from __future__ import annotations

import sys

from implicit_surrogate.pipeline.runner import main


if __name__ == "__main__":
    raise SystemExit(main(["run-cpf", *sys.argv[1:]]))
