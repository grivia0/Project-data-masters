def stage3(ctx):
    """Stage 3: hash quality, chaining vs open addressing, the load-factor sweep, consistent hashing."""
    info = stage3_correct(ctx)
    ctx = stage3_hash(ctx)
    df, m = stage3_load(ctx)
    ctx = stage3_ring(ctx)
    ctx["hash"].update({"slots": m, "correct": bool(info["ok_chaining"] and info["ok_open"]),
                        "sweep": df.to_dict("records")})
    return ctx


ctx = stage3(ctx)
