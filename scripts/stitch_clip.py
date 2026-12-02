#!/usr/bin/env python3
"""Stitch sequential patrol image frames into an H.264 MP4 and matching telemetry JSON."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Iterable, Sequence

CLIP_DIR_NAME = "uav0000268_05773_v"
DEFAULT_MAX_FRAMES = 450
DEFAULT_FPS = 15
DEFAULT_START_TIME = "00:01:00"
DEFAULT_ZONES: tuple[str, ...] = ("Main Gate", "Perimeter North", "Garage")
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


@dataclass(frozen=True)
class VideoMetadata:
    """Verified metadata extracted from an encoded MP4 file."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    file_size_bytes: int


def _natural_sort_key(path: Path) -> list[int | str]:
    """Return a sort key that orders embedded integers numerically."""
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(part) if part.isdigit() else part for part in parts]


def find_clip_directory(
    clip_name: str = CLIP_DIR_NAME,
    search_roots: Sequence[Path] | None = None,
) -> Path:
    """Locate the frame directory in the current workspace or parent directories."""
    if search_roots is None:
        search_roots = (Path.cwd(), Path(__file__).resolve().parent)

    visited: set[Path] = set()
    for root in search_roots:
        resolved = root.resolve()
        for base in (resolved, *resolved.parents):
            if base in visited:
                continue
            visited.add(base)
            for candidate in (base / "raw_clips" / clip_name, base / clip_name):
                if candidate.is_dir():
                    return candidate

    raise FileNotFoundError(
        f"Could not locate '{clip_name}' under current workspace or parent directories."
    )


def infer_project_root(clip_dir: Path) -> Path:
    """Infer the project root directory from the located clip path or script path."""
    if clip_dir.parent.name == "raw_clips":
        return clip_dir.parent.parent
    script_parent = Path(__file__).resolve().parent
    if script_parent.name == "scripts":
        return script_parent.parent
    return Path.cwd()


def collect_frames(clip_dir: Path, max_frames: int | None) -> list[Path]:
    """Collect valid image frames in natural sorted order and apply optional slicing."""
    frames = [
        path
        for path in clip_dir.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    frames.sort(key=_natural_sort_key)

    if not frames:
        raise FileNotFoundError(f"No supported image frames found in {clip_dir}")

    if max_frames is not None:
        if max_frames <= 0:
            raise ValueError(f"max_frames must be positive, got {max_frames}")
        frames = frames[:max_frames]

    return frames


def resolve_ffmpeg_executable() -> tuple[str, bool]:
    """Return the ffmpeg executable path and whether it was found on PATH."""
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path, True

    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        return imageio_ffmpeg.get_ffmpeg_exe(), False
    except Exception as exc:  # pragma: no cover - environment fallback
        raise FileNotFoundError(
            "ffmpeg was not found on PATH and no fallback binary is available. "
            "Install ffmpeg (e.g. `brew install ffmpeg`) and ensure it is on PATH."
        ) from exc


def _escape_concat_path(path: Path) -> str:
    """Escape single quotes for ffmpeg concat demuxer file entries."""
    return str(path.resolve()).replace("'", "'\\''")


def encode_video(
    frames: Sequence[Path],
    output_path: Path,
    fps: int,
    ffmpeg_exe: str,
) -> None:
    """Encode sequential image frames into a browser-compatible H.264 MP4."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame_duration = 1.0 / fps

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".txt",
        delete=False,
    ) as tmp_file:
        concat_file = Path(tmp_file.name)
        for frame in frames:
            tmp_file.write(f"file '{_escape_concat_path(frame)}'\n")
            tmp_file.write(f"duration {frame_duration:.10f}\n")
        # ffmpeg concat demuxer requires repeating the final entry without duration
        # so the last frame is held for its full frame duration.
        tmp_file.write(f"file '{_escape_concat_path(frames[-1])}'\n")

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "23",
        "-frames:v",
        str(len(frames)),
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed with exit code {result.returncode}:\n{result.stderr}"
            )
    finally:
        concat_file.unlink(missing_ok=True)


def verify_mp4(output_path: Path, ffmpeg_exe: str) -> VideoMetadata:
    """Verify the generated MP4 and return its resolution, FPS, frame count, and duration."""
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError(f"Output MP4 is missing or empty: {output_path}")

    file_size_bytes = output_path.stat().st_size

    # Prefer OpenCV if available in the environment.
    try:
        import cv2  # type: ignore[import-untyped]

        cap = cv2.VideoCapture(str(output_path))
        if cap.isOpened():
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if width > 0 and height > 0 and fps > 0 and frame_count > 0:
                return VideoMetadata(
                    width=width,
                    height=height,
                    fps=fps,
                    frame_count=frame_count,
                    duration_sec=frame_count / fps,
                    file_size_bytes=file_size_bytes,
                )
    except ImportError:
        pass

    # Fallback: decode-check with ffmpeg to extract verified stream metadata and frame count.
    probe_cmd = [
        ffmpeg_exe,
        "-v",
        "info",
        "-i",
        str(output_path),
        "-map",
        "0:v:0",
        "-c",
        "copy",
        "-f",
        "null",
        "-",
    ]
    probe = subprocess.run(probe_cmd, capture_output=True, text=True, check=False)
    if probe.returncode != 0:
        raise RuntimeError(f"MP4 verification failed:\n{probe.stderr}")

    stderr = probe.stderr
    res_match = re.search(r"Stream #0:\d+.*Video:.*?,\s*(\d+)x(\d+)", stderr)
    fps_match = re.search(r"(\d+(?:\.\d+)?)\s+fps\b", stderr)
    frames_match = re.findall(r"frame=\s*(\d+)", stderr)
    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)

    if not res_match or not fps_match or not frames_match:
        raise RuntimeError(
            f"Could not parse MP4 metadata from ffmpeg output:\n{stderr}"
        )

    width = int(res_match.group(1))
    height = int(res_match.group(2))
    fps = float(fps_match.group(1))
    frame_count = int(frames_match[-1])

    if dur_match:
        hours, minutes, seconds = dur_match.groups()
        duration_sec = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    else:
        duration_sec = frame_count / fps

    return VideoMetadata(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration_sec,
        file_size_bytes=file_size_bytes,
    )


def generate_telemetry(
    duration_sec: float,
    start_time: str = DEFAULT_START_TIME,
    zones: Iterable[str] = DEFAULT_ZONES,
    zone_dwell_sec: int = 10,
) -> list[dict[str, object]]:
    """Generate per-second drone telemetry records covering the duration of the clip."""
    zone_list = tuple(zones)
    if not zone_list:
        raise ValueError("zones must not be empty")
    if zone_dwell_sec <= 0:
        raise ValueError(f"zone_dwell_sec must be positive, got {zone_dwell_sec}")

    try:
        base_dt = datetime.strptime(start_time, "%H:%M:%S")
    except ValueError as exc:
        raise ValueError(
            f"Invalid start_time '{start_time}'. Expected HH:MM:SS format."
        ) from exc

    total_seconds = max(1, math.ceil(duration_sec))
    records: list[dict[str, object]] = []

    for sec in range(total_seconds):
        clock_dt = base_dt + timedelta(seconds=sec)
        zone = zone_list[(sec // zone_dwell_sec) % len(zone_list)]
        # Smooth patrol profile around 30 m altitude with gentle battery drain.
        altitude_m = round(30.0 + 2.5 * math.sin(sec / 4.0), 1)
        battery_pct = round(max(10.0, 88.0 - sec * 0.15), 1)

        records.append(
            {
                "timestamp_sec": sec,
                "clock_time": clock_dt.strftime("%H:%M:%S"),
                "zone": zone,
                "altitude_m": altitude_m,
                "battery_pct": battery_pct,
                "status": "PATROLLING",
            }
        )

    return records


def write_telemetry(records: Sequence[dict[str, object]], output_path: Path) -> None:
    """Write telemetry records to a formatted JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for clip stitching and telemetry generation."""
    parser = argparse.ArgumentParser(
        description="Stitch uav0000268_05773_v frames into sample_patrol.mp4 and telemetry.json."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help=f"Optional path to the frame folder (defaults to locating {CLIP_DIR_NAME}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output MP4 path (defaults to <project_root>/data/sample_patrol.mp4).",
    )
    parser.add_argument(
        "--telemetry-output",
        type=Path,
        default=None,
        help="Output telemetry JSON path (defaults to <project_root>/data/telemetry.json).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=DEFAULT_MAX_FRAMES,
        help=f"Maximum number of frames to include (default: {DEFAULT_MAX_FRAMES}).",
    )
    parser.add_argument(
        "--all-frames",
        action="store_true",
        help="Include all available frames instead of slicing to --max-frames.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help=f"Output video frame rate in FPS (default: {DEFAULT_FPS}).",
    )
    parser.add_argument(
        "--start-time",
        type=str,
        default=DEFAULT_START_TIME,
        help=f"Initial telemetry clock_time in HH:MM:SS (default: {DEFAULT_START_TIME}).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the frame stitching, verification, and telemetry generation pipeline."""
    args = parse_args(argv)

    clip_dir = (
        args.input_dir.resolve()
        if args.input_dir is not None
        else find_clip_directory(CLIP_DIR_NAME)
    )
    if not clip_dir.is_dir():
        raise FileNotFoundError(f"Frame directory does not exist: {clip_dir}")

    project_root = infer_project_root(clip_dir)
    output_mp4 = (
        args.output.resolve()
        if args.output is not None
        else project_root / "data" / "sample_patrol.mp4"
    )
    telemetry_path = (
        args.telemetry_output.resolve()
        if args.telemetry_output is not None
        else project_root / "data" / "telemetry.json"
    )

    max_frames = None if args.all_frames else args.max_frames
    frames = collect_frames(clip_dir, max_frames=max_frames)

    ffmpeg_exe, on_path = resolve_ffmpeg_executable()
    if not on_path:
        print(
            f"[warn] 'ffmpeg' not found on PATH; using fallback binary: {ffmpeg_exe}",
            file=sys.stderr,
        )

    print(f"Source frames: {clip_dir} ({len(frames)} frames selected)")
    encode_video(frames=frames, output_path=output_mp4, fps=args.fps, ffmpeg_exe=ffmpeg_exe)

    meta = verify_mp4(output_mp4, ffmpeg_exe=ffmpeg_exe)
    size_mb = meta.file_size_bytes / (1024 * 1024)

    telemetry = generate_telemetry(
        duration_sec=meta.duration_sec,
        start_time=args.start_time,
    )
    write_telemetry(telemetry, telemetry_path)

    print("\n--- Verification Summary ---")
    print(f"MP4 Output  : {output_mp4}")
    print(f"Resolution  : {meta.width}x{meta.height}")
    print(f"FPS         : {meta.fps:.2f}")
    print(f"Frame Count : {meta.frame_count}")
    print(f"Duration    : {meta.duration_sec:.2f} s")
    print(f"File Size   : {size_mb:.2f} MB ({meta.file_size_bytes:,} bytes)")
    print(f"Telemetry   : {telemetry_path} ({len(telemetry)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
