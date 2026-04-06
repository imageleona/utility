"""
Bipartite frame extraction and re-synthesis.

Default input:  <repo>/YOLO11pose/dataset  (all .mp4 under this tree)
Default output: <repo>/utility/processed_output

conda create -n frame_pipeline python=3.11
conda activate frame_pipeline
conda install -c conda-forge ffmpeg

Stdlib only. Requires ffmpeg and ffprobe on PATH.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def which(name: str):
    return shutil.which(name)


def die_missing(name: str) -> None:
    logging.error(
        "%s not on PATH. Create a dedicated env (not base): "
        "conda create -n frame_pipeline python=3.11 && conda activate frame_pipeline && "
        "conda install -c conda-forge ffmpeg",
        name,
    )
    sys.exit(2)


def ffprobe_duration(video: Path, ffprobe_bin: str) -> float:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        logging.error(
            "ffprobe rc=%s for %s\ncmd: %s\nstderr: %s",
            proc.returncode,
            video,
            " ".join(cmd),
            proc.stderr.strip(),
        )
        raise RuntimeError("ffprobe failed")
    return float(proc.stdout.strip())


def run_ffmpeg(cmd: list, label: str) -> bool:
    logging.info("%s: %s", label, " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        logging.error(
            "ffmpeg failed %s rc=%s\ncmd: %s\nstderr: %s",
            label,
            proc.returncode,
            " ".join(cmd),
            proc.stderr.strip(),
        )
        return False
    return True


def count_jpgs(d: Path) -> int:
    if not d.is_dir():
        return 0
    return len([x for x in d.iterdir() if x.suffix.lower() == ".jpg"])


def sanitize(s: str) -> str:
    s = re.sub(r'[<>:"/\\|?*]', "_", s).strip().strip(".")
    return s or "unnamed"


def output_dir_suffix(scan_root: Path, video: Path) -> str:
    """Unique token from scan_root-relative path + stem (collision-safe)."""
    try:
        rel = video.resolve().relative_to(scan_root.resolve())
    except ValueError:
        rel = video.name
        logging.warning("Path not under %s: %s — using filename only for output id", scan_root, video)
        return sanitize(Path(rel).stem)
    parts = [sanitize(p) for p in rel.parent.parts] + [sanitize(rel.stem)]
    return "_".join(parts)


def default_input_and_output() -> tuple[Path, Path]:
    """Paths relative to this file: utility/ next to YOLO11pose/."""
    utility_dir = Path(__file__).resolve().parent
    repo_root = utility_dir.parent
    input_dir = repo_root / "YOLO11pose" / "dataset"
    output_dir = utility_dir / "processed_output"
    return input_dir, output_dir


def resolve_bin(user: str) -> str:
    if Path(user).is_file():
        return str(Path(user).resolve())
    w = which(user)
    return w if w else user


def main() -> int:
    default_in, default_out = default_input_and_output()
    ap = argparse.ArgumentParser(
        description="Extract bipartite frames from videos under YOLO11pose/dataset; write under utility/.",
    )
    ap.add_argument(
        "input_root",
        type=Path,
        nargs="?",
        default=default_in,
        help=f"Directory tree to scan for .mp4 (default: {default_in})",
    )
    ap.add_argument(
        "--output-root",
        type=Path,
        default=default_out,
        help=f"Parent for processed_* output dirs (default: {default_out})",
    )
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    ff = resolve_bin(args.ffmpeg)
    fp = resolve_bin(args.ffprobe)
    if not Path(ff).is_file() and which(args.ffmpeg) is None:
        die_missing("ffmpeg")
    if not Path(fp).is_file() and which(args.ffprobe) is None:
        die_missing("ffprobe")

    dataset_root = args.input_root.resolve()
    if not dataset_root.is_dir():
        logging.error("Not a directory: %s", dataset_root)
        return 1

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    vids: list[Path] = []
    for walk_root, _dirs, files in os.walk(dataset_root):
        for f in files:
            if f.lower().endswith(".mp4"):
                vids.append(Path(walk_root) / f)
    vids.sort(key=lambda p: str(p).lower())
    logging.info("%s: %d mp4", dataset_root, len(vids))

    ok, fail = 0, 0

    for video in vids:
        if not video.is_file():
            logging.error("Missing file: %s", video)
            fail += 1
            continue
        try:
            D = ffprobe_duration(video, fp)
        except Exception:
            fail += 1
            continue
        if D <= 0:
            logging.error("Bad duration %s for %s", D, video)
            fail += 1
            continue

        M = D / 2.0
        S = D - M
        R = 30.0 / M
        vf = "fps=" + str(R)

        suffix = output_dir_suffix(dataset_root, video)
        parent = out_root / ("processed_" + suffix)
        f1 = parent / "f1_frames"
        f2 = parent / "f2_frames"
        f3 = parent / "f3_videos"
        f1.mkdir(parents=True, exist_ok=True)
        f2.mkdir(parents=True, exist_ok=True)
        f3.mkdir(parents=True, exist_ok=True)

        vp = str(video.resolve())
        p1 = str(f1 / "frame_%02d.jpg")
        p2 = str(f2 / "frame_%02d.jpg")

        cmd1 = [
            ff, "-y", "-i", vp, "-ss", "0", "-t", str(M),
            "-vf", vf, "-vframes", "30", "-an", p1,
        ]
        if not run_ffmpeg(cmd1, "f1 " + video.name):
            fail += 1
            continue
        if count_jpgs(f1) != 30:
            logging.error("f1_frames: expected 30 JPG for %s, skip synth", video)
            fail += 1
            continue

        cmd2 = [
            ff, "-y", "-i", vp, "-ss", str(M), "-t", str(S),
            "-vf", vf, "-vframes", "30", "-an", p2,
        ]
        if not run_ffmpeg(cmd2, "f2 " + video.name):
            fail += 1
            continue
        if count_jpgs(f2) != 30:
            logging.error("f2_frames: expected 30 JPG for %s, skip synth", video)
            fail += 1
            continue

        v1 = str(f3 / "first_half_30.mp4")
        v2 = str(f3 / "second_half_30.mp4")
        cmd3 = [
            ff, "-y", "-framerate", "15", "-i", str(f1 / "frame_%02d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-fps_mode", "cfr", "-an", v1,
        ]
        cmd4 = [
            ff, "-y", "-framerate", "15", "-i", str(f2 / "frame_%02d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-fps_mode", "cfr", "-an", v2,
        ]
        if not run_ffmpeg(cmd3, "synth1 " + video.name):
            fail += 1
            continue
        if not run_ffmpeg(cmd4, "synth2 " + video.name):
            fail += 1
            continue
        ok += 1
        logging.info("OK %s -> %s", video, parent)

    logging.info("succeeded=%s failed=%s out=%s", ok, fail, out_root)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
