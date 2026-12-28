from implicit_surrogate.pipeline.stages import build_context


for benchmark in ("synthetic", "ieee118"):
    context = build_context(benchmark, mode="smoke")
    if context.dataset is None:
        print(benchmark, context.status)
    else:
        print(benchmark, len(context.dataset.train), context.dataset.metadata)

