"""Canonical NRGD entry point for the archived allocation experiment.

The implementation remains in ``run_ga_nrl_experiments.py`` for reproducible
historical commands; this wrapper exposes the formal NRGD name for new
appendix workflows.
"""

from run_ga_nrl_experiments import main, run

__all__ = ["main", "run"]

if __name__ == "__main__":
    raise SystemExit(main())
