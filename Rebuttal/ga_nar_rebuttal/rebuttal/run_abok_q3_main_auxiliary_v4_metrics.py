"""Evaluate V4 geometry against reused V3 labels on fixed physical probes."""

from rebuttal import run_abok_q3_active_modulation_v3_metrics as runner


if __name__ == "__main__":
    runner.PROTOCOL = "ABOK_Q3_MAIN_AUXILIARY_V4_METRICS"
    runner.main()
