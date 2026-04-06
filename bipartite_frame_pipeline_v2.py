"""
Bipartite frame extraction and re-synthesis (v2).

Same input as v1: recursive .mp4 under default <repo>/YOLO11pose/dataset.

Differences from bipartite_frame_pipeline.py:
  - Default --frames-per-half is 150 (v1 uses 30).
  - JPEG sequences use a width wide enough for the frame count (e.g. %%03d for 150).
  - Extraction uses fps=n/M per half (M = half the source duration) so JPEGs sample each
    half uniformly; synthesis uses a **fixed** output FPS (--synth-out-fps, default 25) and
    -frames:v N so every synthesized MP4 has exactly N frames and the same duration.
  - Output layout: <utility>/processed_output_v2/<action_name>/<suffix>/
    with f1_frames/, f2_frames/, f3_videos/first_half_<N>.mp4 and second_half_<N>.mp4.

  - Optional dataset mirror (pass --write-dataset): <utility>/processed_output_v2_dataset/
    <action>/video_01.mp4, video_02.mp4, ... (flat; no per-clip subfolders). Consecutive
    pairs are first then second half of each source clip, per action, same sort order.

action_name is the first directory under the dataset root (e.g. dataset/handclap/x.mp4
→ handclap). Files directly under the dataset root go to action folder _root (warning logged).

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


def action_name_for_video(dataset_root: Path, video: Path) -> str:
    """First path component under dataset_root, or _root if the file is at dataset root."""
    try:
        rel = video.resolve().relative_to(dataset_root.resolve())
    except ValueError:
        logging.warning("Path not under %s: %s — using _flat for action", dataset_root, video)
        return "_flat"
    parts = rel.parts
    if len(parts) < 2:
        logging.warning(
            "Video directly under dataset root (no action subdir): %s — using _root",
            video,
        )
        return "_root"
    return sanitize(parts[0])


def jpeg_pattern_spec(frames_per_half: int) -> str:
    """printf width for frame_NNN.jpg (at least 3 for 100+ frames)."""
    w = max(3, len(str(frames_per_half)))
    return f"%0{w}d"


def default_input_and_output() -> tuple[Path, Path]:
    """Paths relative to this file: utility/ next to YOLO11pose/."""
    utility_dir = Path(__file__).resolve().parent
    repo_root = utility_dir.parent
    input_dir = repo_root / "YOLO11pose" / "dataset"
    output_dir = utility_dir / "processed_output_v2"
    return input_dir, output_dir


def default_dataset_output() -> Path:
    """Sibling of processed_output_v2: flat class-style layout for downstream tools."""
    return Path(__file__).resolve().parent / "processed_output_v2_dataset"


def resolve_bin(user: str) -> str:
    if Path(user).is_file():
        return str(Path(user).resolve())
    w = which(user)
    return w if w else user


def main() -> int:
    default_in, default_out = default_input_and_output()
    default_ds = default_dataset_output()
    ap = argparse.ArgumentParser(
        description=(
            "Extract bipartite frames (v2): N frames per half under "
            "processed_output_v2/<action>/<suffix>/. "
            "Optional --write-dataset mirrors halves to processed_output_v2_dataset/<action>/video_XX.mp4."
        ),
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
        help=f"Parent for processed_output_v2/<action>/... (default: {default_out})",
    )
    ap.add_argument(
        "--dataset-root",
        type=Path,
        default=default_ds,
        help=f"Parent for processed_output_v2_dataset/<action>/video_XX.mp4 (default: {default_ds})",
    )
    ap.add_argument(
        "--write-dataset",
        action="store_true",
        help="Also copy synthesized first/second half MP4s into dataset-root (opt-in; saves disk if omitted).",
    )
    ap.add_argument(
        "--skip-dataset",
        action="store_true",
        help="Do not write dataset layout even if --write-dataset was set (for scripting overrides).",
    )
    ap.add_argument(
        "--frames-per-half",
        type=int,
        default=150,
        help="Frames extracted from each half and encoded in each synthesized clip (default: 150)",
    )
    ap.add_argument(
        "--synth-out-fps",
        type=float,
        default=25.0,
        help="Fixed CFR for synthesized MP4s; duration = frames-per-half / this (default: 25)",
    )
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    n = args.frames_per_half
    if n < 1:
        logging.error("--frames-per-half must be >= 1")
        return 1
    synth_out_fps = float(args.synth_out_fps)
    if synth_out_fps <= 0:
        logging.error("--synth-out-fps must be > 0")
        return 1

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    logging.info(
        "Each synthesized half: %d frames @ %.6g fps CFR (%.6g s each)",
        n,
        synth_out_fps,
        n / synth_out_fps,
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

    write_dataset = bool(args.write_dataset) and not bool(args.skip_dataset)
    dataset_root_out: Path | None = None
    if write_dataset:
        dataset_root_out = args.dataset_root.resolve()
        dataset_root_out.mkdir(parents=True, exist_ok=True)
        logging.info("Dataset mirror enabled -> %s", dataset_root_out)

    per_action_next: dict[str, int] = {}

    vids: list[Path] = []
    for walk_root, _dirs, files in os.walk(dataset_root):
        for f in files:
            if f.lower().endswith(".mp4"):
                vids.append(Path(walk_root) / f)
    vids.sort(key=lambda p: str(p).lower())
    logging.info("%s: %d mp4", dataset_root, len(vids))

    pct = jpeg_pattern_spec(n)
    frame_file = f"frame_{pct}.jpg"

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
        S = max(D - M, 0.0)
        # Round fps expression so ffmpeg gets a stable rational; still targets n frames per half-wall-time.
        R = float(n) / M if M > 0 else float(n)
        vf = "fps=" + format(R, ".12g")

        action = action_name_for_video(dataset_root, video)
        suffix = output_dir_suffix(dataset_root, video)
        parent = out_root / action / suffix
        f1 = parent / "f1_frames"
        f2 = parent / "f2_frames"
        f3 = parent / "f3_videos"
        f1.mkdir(parents=True, exist_ok=True)
        f2.mkdir(parents=True, exist_ok=True)
        f3.mkdir(parents=True, exist_ok=True)

        vp = str(video.resolve())
        p1 = str(f1 / frame_file)
        p2 = str(f2 / frame_file)

        cmd1 = [
            ff, "-y", "-i", vp, "-ss", "0", "-t", str(M),
            "-vf", vf, "-vframes", str(n), "-an", p1,
        ]
        if not run_ffmpeg(cmd1, "f1 " + video.name):
            fail += 1
            continue
        if count_jpgs(f1) != n:
            logging.error("f1_frames: expected %d JPG for %s, skip synth", n, video)
            fail += 1
            continue

        cmd2 = [
            ff, "-y", "-i", vp, "-ss", str(M), "-t", str(S),
            "-vf", vf, "-vframes", str(n), "-an", p2,
        ]
        if not run_ffmpeg(cmd2, "f2 " + video.name):
            fail += 1
            continue
        if count_jpgs(f2) != n:
            logging.error("f2_frames: expected %d JPG for %s, skip synth", n, video)
            fail += 1
            continue

        half_a = f"first_half_{n}.mp4"
        half_b = f"second_half_{n}.mp4"
        v1path = str(f3 / half_a)
        v2path = str(f3 / half_b)
        img1 = str(f1 / frame_file)
        img2 = str(f2 / frame_file)
        sfp = str(synth_out_fps)
        cmd3 = [
            ff,
            "-y",
            "-framerate",
            sfp,
            "-i",
            img1,
            "-frames:v",
            str(n),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            sfp,
            "-fps_mode",
            "cfr",
            "-an",
            v1path,
        ]
        cmd4 = [
            ff,
            "-y",
            "-framerate",
            sfp,
            "-i",
            img2,
            "-frames:v",
            str(n),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            sfp,
            "-fps_mode",
            "cfr",
            "-an",
            v2path,
        ]
        if not run_ffmpeg(cmd3, "synth1 " + video.name):
            fail += 1
            continue
        if not run_ffmpeg(cmd4, "synth2 " + video.name):
            fail += 1
            continue

        if write_dataset and dataset_root_out is not None:
            i = per_action_next.setdefault(action, 1)
            ds_action = dataset_root_out / action
            ds_action.mkdir(parents=True, exist_ok=True)
            dst1 = ds_action / f"video_{i:02d}.mp4"
            dst2 = ds_action / f"video_{i + 1:02d}.mp4"
            try:
                shutil.copy2(v1path, dst1)
                shutil.copy2(v2path, dst2)
            except OSError as e:
                logging.error(
                    "Dataset copy failed for %s (synth OK under %s): %s",
                    video,
                    parent,
                    e,
                )
            else:
                per_action_next[action] = i + 2
                logging.debug("Dataset: %s -> %s , %s", video, dst1, dst2)

        ok += 1
        logging.info("OK %s -> %s", video, parent)

    logging.info("succeeded=%s failed=%s out=%s", ok, fail, out_root)
    if write_dataset and dataset_root_out is not None:
        logging.info("dataset_out=%s", dataset_root_out)
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
