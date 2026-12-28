"""Replay the original 24-center cost frontier on fixed DRS curvature probes."""

from rebuttal import run_abok_drs_output_curvature as runner


if __name__ == "__main__":
    runner.PROTOCOL = "ABOK_DRS_OUTPUT_CURVATURE_FRONTIER24_V2"
    runner.main()
