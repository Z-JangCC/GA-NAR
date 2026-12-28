"""Run the corrected fixed-layer-scale V3 protocol in a fresh directory."""

from rebuttal import run_abok_q3_active_modulation_v2 as runner


if __name__ == "__main__":
    runner.PROTOCOL = "ABOK_Q3_ACTIVE_MODULATION_V3"
    runner.main()
