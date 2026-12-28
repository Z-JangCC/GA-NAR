from implicit_surrogate.pipeline.stages import build_context, run_jvp_preflight


for benchmark in ("synthetic", "ieee118"):
    context = build_context(benchmark, mode="smoke")
    if context.dataset is None:
        print(benchmark, context.status)
        continue
    checks = run_jvp_preflight(context)
    print(benchmark, [{"index": check.point_index, "error": check.absolute_error, "tolerance": check.tolerance, "passed": check.passed} for check in checks])

