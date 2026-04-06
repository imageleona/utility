from pathlib import Path

p = Path(__file__).resolve().parent / "bipartite_frame_pipeline_v2.py"
t = p.read_text(encoding="utf-8")
old = """    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    ff = resolve_bin(args.ffmpeg)"""
new = """    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    logging.info(
        "Each synthesized half: %d frames @ %.6g fps CFR (%.6g s each)",
        n,
        synth_out_fps,
        n / synth_out_fps,
    )

    ff = resolve_bin(args.ffmpeg)"""
if old not in t:
    raise SystemExit("block1 not found")
t = t.replace(old, new, 1)
old2 = """        M = D / 2.0
        S = D - M
        R = float(n) / M
        vf = "fps=" + str(R)"""
new2 = """        M = D / 2.0
        S = max(D - M, 0.0)
        R = float(n) / M if M > 0 else float(n)
        vf = "fps=" + format(R, ".12g")"""
if old2 not in t:
    raise SystemExit("block2 not found")
t = t.replace(old2, new2, 1)
p.write_text(t, encoding="utf-8")
print("patched")
