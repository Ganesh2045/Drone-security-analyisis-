from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

# Ensure project root is importable when running `python scripts/vlm_bakeoff.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

from src.vision.extractor import extract_keyframes
from src.vision.vlm_client import VLMClient


def run_provider_on_frames(
    client: VLMClient,
    keyframes: list[dict[str, Any]],
    label: str,
) -> dict[int, dict[str, Any]]:
  """Run VLM analysis across keyframes; return map keyed by timestamp_sec."""
  results: dict[int, dict[str, Any]] = {}
  for kf in keyframes:
    sec = kf["timestamp_sec"]
    try:
      out = client.analyze_frame(
          frame_bgr=kf["frame_bgr"],
          telemetry=kf["telemetry"],
      )
      results[sec] = {
          "status": "ok",
          "latency_ms": out.get("latency_ms", -1.0),
          "caption": out.get("caption", ""),
          "objects": out.get("objects", []),
      }
    except Exception as exc:
      results[sec] = {
          "status": "error",
          "latency_ms": -1.0,
          "caption": f"[{label} error: {exc}]",
          "objects": [],
      }
  return results


def main() -> None:
  video_path = Path("data/sample_patrol.mp4")
  telemetry_path = Path("data/telemetry.json")

  assert video_path.exists(), f"Missing video at {video_path}"

  keyframes = extract_keyframes(
      video_path=video_path,
      telemetry_path=telemetry_path if telemetry_path.exists() else None,
      sample_fps=1.0,
      motion_threshold_pct=1.0,
      max_keyframes=8,  # 5-8 keyframes keeps the bake-off fast
      include_first_frame=True,
  )
  assert len(keyframes) > 0, (
      "No keyframes extracted; try lowering motion_threshold_pct."
  )
  print(f"Extracted {len(keyframes)} keyframes for VLM bake-off.\n")

  ollama_model = os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:7b")
  gemini_model = os.getenv("GEMINI_VLM_MODEL", "gemini-2.5-flash")

  ollama_client = VLMClient(provider="ollama", model=ollama_model)
  gemini_client = VLMClient(provider="gemini", gemini_model=gemini_model)

  ollama_res = run_provider_on_frames(
      ollama_client, keyframes, f"ollama:{ollama_model}"
  )
  gemini_res = run_provider_on_frames(
      gemini_client, keyframes, f"gemini:{gemini_model}"
  )

  # Side-by-side console table
  header = (
      f"{'Time':<8} | {'Zone':<16} | "
      f"{'Ollama (ms)':<12} | {'Gemini (ms)':<12} | "
      f"{'Ollama Caption':<42} | {'Gemini Caption'}"
  )
  print(header)
  print("-" * len(header))

  report_rows: list[dict[str, Any]] = []
  for kf in keyframes:
    sec = kf["timestamp_sec"]
    clock = kf["clock_time"]
    zone = kf["zone"]
    o = ollama_res[sec]
    g = gemini_res[sec]

    o_lat = f"{o['latency_ms']:.1f}" if o["status"] == "ok" else "ERR"
    g_lat = f"{g['latency_ms']:.1f}" if g["status"] == "ok" else "ERR"

    o_cap_short = (o["caption"][:39] + "...") if len(o["caption"]) > 42 else o["caption"]
    print(
        f"{clock:<8} | {zone:<16} | "
        f"{o_lat:<12} | {g_lat:<12} | "
        f"{o_cap_short:<42} | {g['caption']}"
    )

    report_rows.append({
        "timestamp_sec": sec,
        "clock_time": clock,
        "zone": zone,
        "motion_score_pct": kf["motion_score_pct"],
        "ollama_model": ollama_model,
        "ollama_latency_ms": o["latency_ms"],
        "ollama_caption": o["caption"],
        "ollama_objects": o["objects"],
        "gemini_model": gemini_model,
        "gemini_latency_ms": g["latency_ms"],
        "gemini_caption": g["caption"],
        "gemini_objects": g["objects"],
    })

  # Compute average latency for successful calls
  o_lats = [r["ollama_latency_ms"] for r in report_rows if r["ollama_latency_ms"] >= 0]
  g_lats = [r["gemini_latency_ms"] for r in report_rows if r["gemini_latency_ms"] >= 0]

  print("\nSummary Metrics:")
  if o_lats:
    print(f"  Ollama ({ollama_model}) avg latency: {sum(o_lats)/len(o_lats):.1f} ms over {len(o_lats)} frames")
  if g_lats:
    print(f"  Gemini ({gemini_model}) avg latency: {sum(g_lats)/len(g_lats):.1f} ms over {len(g_lats)} frames")

  out_dir = Path("docs")
  out_dir.mkdir(parents=True, exist_ok=True)
  out_file = out_dir / "vlm_bakeoff_results.json"
  out_file.write_text(json.dumps(report_rows, indent=2), encoding="utf-8")
  print(f"\nSaved full benchmark data to {out_file}")


if __name__ == "__main__":
  main()