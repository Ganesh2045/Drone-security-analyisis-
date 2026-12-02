from __future__ import annotations

from datetime import datetime, timedelta
import heapq
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_ZONES: tuple[str, ...] = ("Main Gate", "Perimeter North", "Garage")


def get_video_info(video_path: str | Path) -> dict[str, float | int]:
  """Return FPS, frame count, resolution, and duration in seconds for a video."""
  video_file = Path(video_path)
  if not video_file.exists():
    return {"fps": 15.0, "frame_count": 0, "duration_sec": 0.0, "width": 0, "height": 0}

  cap = cv2.VideoCapture(str(video_file))
  if not cap.isOpened():
    return {"fps": 15.0, "frame_count": 0, "duration_sec": 0.0, "width": 0, "height": 0}

  try:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
      fps = 15.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_sec = (frame_count / fps) if frame_count > 0 else 0.0
    return {
        "fps": fps,
        "frame_count": frame_count,
        "duration_sec": round(duration_sec, 2),
        "width": width,
        "height": height,
    }
  finally:
    cap.release()


def _synthetic_record(
    sec: int,
    base_clock_time: str = "00:01:00",
    zone_dwell_sec: int = 10,
) -> dict[str, Any]:
  """Build a deterministic per-second telemetry record."""
  try:
    base_dt = datetime.strptime(base_clock_time, "%H:%M:%S")
  except ValueError:
    base_dt = datetime.strptime("00:01:00", "%H:%M:%S")
  clock_dt = base_dt + timedelta(seconds=max(0, sec))
  zone = DEFAULT_ZONES[(max(0, sec) // max(1, zone_dwell_sec)) % len(DEFAULT_ZONES)]
  return {
      "timestamp_sec": sec,
      "clock_time": clock_dt.strftime("%H:%M:%S"),
      "zone": zone,
      "altitude_m": round(30.0 + 2.5 * math.sin(sec / 4.0), 1),
      "battery_pct": round(max(10.0, 88.0 - sec * 0.15), 1),
      "status": "PATROLLING",
  }


def sync_telemetry_for_duration(
    telemetry_map: dict[int, dict[str, Any]],
    duration_sec: float,
    base_clock_time: str = "00:01:00",
) -> dict[int, dict[str, Any]]:
  """Ensure telemetry covers every second [0, ceil(duration_sec)) of a clip."""
  total_seconds = max(1, math.ceil(duration_sec))
  if telemetry_map and 0 in telemetry_map:
    start_clock = str(telemetry_map[0].get("clock_time", base_clock_time))
  elif telemetry_map:
    first_sec = min(telemetry_map.keys())
    try:
      first_dt = datetime.strptime(
          str(telemetry_map[first_sec].get("clock_time", base_clock_time)),
          "%H:%M:%S",
      )
      start_clock = (first_dt - timedelta(seconds=first_sec)).strftime("%H:%M:%S")
    except ValueError:
      start_clock = base_clock_time
  else:
    start_clock = base_clock_time

  synced: dict[int, dict[str, Any]] = dict(telemetry_map)
  for sec in range(total_seconds):
    if sec not in synced:
      synced[sec] = _synthetic_record(sec, base_clock_time=start_clock)
  return synced


def load_telemetry_map(telemetry_path: str | Path) -> dict[int, dict[str, Any]]:
  """Load telemetry entries keyed by `timestamp_sec`."""
  path = Path(telemetry_path)
  if not path.exists():
    return {}
  with path.open("r", encoding="utf-8") as f:
    records = json.load(f)
  return {int(item["timestamp_sec"]): item for item in records}


def get_telemetry_for_second(
    telemetry_map: dict[int, dict[str, Any]],
    sec: int,
) -> dict[str, Any]:
  """Return telemetry for `sec`, synthesizing missing timestamps cleanly."""
  if sec in telemetry_map:
    return telemetry_map[sec]
  if not telemetry_map:
    return _synthetic_record(sec)
  base_sec = 0 if 0 in telemetry_map else min(telemetry_map.keys())
  try:
    base_dt = datetime.strptime(
        str(telemetry_map[base_sec].get("clock_time", "00:01:00")),
        "%H:%M:%S",
    ) - timedelta(seconds=base_sec)
    base_clock = base_dt.strftime("%H:%M:%S")
  except ValueError:
    base_clock = "00:01:00"
  return _synthetic_record(sec, base_clock_time=base_clock)


def _motion_score(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
  """Compute percentage of pixels with significant change between two frames."""
  diff = cv2.absdiff(prev_gray, curr_gray)
  blurred = cv2.GaussianBlur(diff, (5, 5), 0)
  _, thresh = cv2.threshold(blurred, 25, 255, cv2.THRESH_BINARY)
  changed_pixels = float(np.count_nonzero(thresh))
  total_pixels = float(thresh.size)
  return (changed_pixels / max(total_pixels, 1.0)) * 100.0


def extract_keyframes(
    video_path: str | Path,
    telemetry_path: str | Path | None = None,
    sample_fps: float = 1.0,
    motion_threshold_pct: float = 1.5,
    max_keyframes: int | None = None,
    include_first_frame: bool = False,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    force_include_first: bool | None = None,
) -> list[dict[str, Any]]:
  """Sample frames from `video_path` across `[start_sec, end_sec]` at `sample_fps`,

  collect motion candidates, keep up to `max_keyframes` highest-motion frames,
  and return them sorted by `timestamp_sec` ascending with synchronized telemetry.
  """
  video_file = Path(video_path)
  assert video_file.exists(), f"Video not found: {video_file}"

  include_first = (
      force_include_first if force_include_first is not None else include_first_frame
  )

  raw_telemetry = load_telemetry_map(telemetry_path) if telemetry_path else {}
  cap = cv2.VideoCapture(str(video_file))
  assert cap.isOpened(), f"Failed to open video: {video_file}"

  native_fps = cap.get(cv2.CAP_PROP_FPS)
  if not native_fps or native_fps <= 0:
    native_fps = 15.0

  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
  duration_sec = (total_frames / native_fps) if total_frames > 0 else 0.0
  telemetry_map = sync_telemetry_for_duration(raw_telemetry, duration_sec)

  start_sec = max(0.0, float(start_sec))
  if duration_sec > 0:
    start_sec = min(start_sec, duration_sec)
  if end_sec is not None:
    end_sec = max(start_sec, float(end_sec))
    if duration_sec > 0:
      end_sec = min(end_sec, duration_sec)

  start_frame = int(round(start_sec * native_fps))
  if start_frame > 0:
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

  frame_interval = max(1, int(round(native_fps / max(sample_fps, 0.1))))
  prev_gray: np.ndarray | None = None
  candidate_frames: list[dict[str, Any]] = []
  top_heap: list[tuple[float, int, int, dict[str, Any]]] = []

  frame_idx = start_frame
  sampled_count = 0
  candidate_idx = 0

  try:
    while True:
      sec = int(round(frame_idx / native_fps))
      if end_sec is not None and sec > end_sec:
        break

      ok, frame = cap.read()
      if not ok:
        break

      elapsed_sec = frame_idx / native_fps
      if elapsed_sec + (0.5 / native_fps) < start_sec:
        frame_idx += 1
        continue

      if (frame_idx - start_frame) % frame_interval == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (640, 360))

        if prev_gray is None:
          motion_pct = 100.0 if include_first else 0.0
        else:
          motion_pct = _motion_score(prev_gray, gray)

        prev_gray = gray

        if (sampled_count == 0 and include_first) or (
            motion_pct >= motion_threshold_pct
        ):
          telemetry = get_telemetry_for_second(telemetry_map, sec)
          score = round(motion_pct, 2)
          item = {
              "frame_id": frame_idx,
              "timestamp_sec": sec,
              "clock_time": telemetry.get("clock_time", f"00:01:{sec % 60:02d}"),
              "zone": telemetry.get("zone", "Main Gate"),
              "telemetry": telemetry,
              "motion_score_pct": score,
              "frame_bgr": frame,
          }
          if max_keyframes is not None and max_keyframes > 0:
            # Prefer higher motion_score_pct; break ties by earlier timestamp.
            entry = (score, -sec, -candidate_idx, item)
            if len(top_heap) < max_keyframes:
              heapq.heappush(top_heap, entry)
            elif entry > top_heap[0]:
              heapq.heapreplace(top_heap, entry)
          else:
            candidate_frames.append(item)
          candidate_idx += 1

        sampled_count += 1

      frame_idx += 1
  finally:
    cap.release()

  if max_keyframes is not None:
    if max_keyframes <= 0:
      return []
    selected = [entry[3] for entry in top_heap]
  else:
    selected = candidate_frames

  selected.sort(key=lambda kf: (kf["timestamp_sec"], kf["frame_id"]))
  return selected