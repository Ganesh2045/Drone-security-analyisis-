from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
  sys.path.insert(0, str(ROOT_DIR))

import src.agent.graph as _graph_mod
import src.agent.summarizer as _summarizer_mod
import src.vision.extractor as _extractor_mod
import src.vision.vlm_client as _vlm_mod

for _mod in (_graph_mod, _extractor_mod, _vlm_mod, _summarizer_mod):
  importlib.reload(_mod)

from src.agent.graph import build_security_agent
from src.agent.state import AgentState
from src.agent.summarizer import (
    answer_followup_question,
    generate_one_sentence_summary,
)
from src.indexing.vector_store import FrameIndexStore
from src.vision.extractor import (
    extract_keyframes,
    get_video_info,
    load_telemetry_map,
    sync_telemetry_for_duration,
)
from src.vision.vlm_client import VLMClient

UPLOADED_VIDEO_PATH = Path("data/uploaded_patrol.mp4")
SYNCED_TELEMETRY_PATH = Path("data/uploaded_telemetry.json")


def _load_cached_events(path: Path) -> list[dict[str, Any]]:
  if not path.exists():
    return []
  raw = json.loads(path.read_text(encoding="utf-8"))
  events: list[dict[str, Any]] = []
  for row in raw:
    caption = row.get("gemini_caption") or row.get("ollama_caption") or ""
    objs = row.get("gemini_objects") or row.get("ollama_objects") or []
    if caption.startswith("[") and "error:" in caption:
      continue
    events.append({
        "frame_id": int(row.get("timestamp_sec", 0)),
        "timestamp_sec": int(row.get("timestamp_sec", 0)),
        "clock_time": str(row.get("clock_time", "00:01:00")),
        "zone": str(row.get("zone", "Main Gate")),
        "objects": objs,
        "activity": "observed activity",
        "caption": caption,
        "confidence": 0.9,
    })
  return events


def _persist_uploaded_video(uploaded_file: Any) -> Path:
  """Write an uploaded Streamlit MP4 file to a working path under data/."""
  UPLOADED_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
  UPLOADED_VIDEO_PATH.write_bytes(uploaded_file.getvalue())
  return UPLOADED_VIDEO_PATH


def _ensure_synced_telemetry_path(
    telemetry_file: Path,
    duration_sec: float,
    is_uploaded: bool,
) -> Path:
  """Ensure a telemetry JSON covers the clip's duration, generating synced records if needed."""
  needed_seconds = max(1, math.ceil(duration_sec))
  existing = load_telemetry_map(telemetry_file) if telemetry_file.exists() else {}
  covers_clip = bool(existing) and max(existing.keys()) >= (needed_seconds - 1)
  if covers_clip and not is_uploaded:
    return telemetry_file

  base_map = existing if not is_uploaded else {}
  synced_map = sync_telemetry_for_duration(base_map, duration_sec)
  ordered_records = [synced_map[sec] for sec in sorted(synced_map.keys())]
  SYNCED_TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
  SYNCED_TELEMETRY_PATH.write_text(
      json.dumps(ordered_records, indent=2) + "\n",
      encoding="utf-8",
  )
  return SYNCED_TELEMETRY_PATH


def _build_tracked_entities_rows(
    tracker: dict[str, Any],
) -> list[dict[str, Any]]:
  """Format entity tracker records into a clean tabular structure."""
  rows: list[dict[str, Any]] = []
  for rec in tracker.values():
    rows.append({
        "entity_key": str(rec.get("entity_key", "")),
        "label": str(rec.get("label", "")),
        "zone": str(rec.get("last_zone", "")),
        "last_clock_time": str(rec.get("last_clock_time", "")),
        "sighting_count": int(rec.get("sighting_count", 0)),
        "consecutive_frames": int(rec.get("consecutive_frames", 0)),
        "first_seen_sec": int(rec.get("first_seen_sec", 0)),
        "last_seen_sec": int(rec.get("last_seen_sec", 0)),
    })
  rows.sort(key=lambda r: (r["last_seen_sec"], r["sighting_count"]), reverse=True)
  return rows


def _build_keyframes_table_rows(
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
  """Format analyzed keyframe events for the summary table."""
  rows: list[dict[str, Any]] = []
  for idx, ev in enumerate(events, start=1):
    objs = ev.get("objects") or []
    rows.append({
        "frame_num": idx,
        "timestamp_sec": int(ev.get("timestamp_sec", 0)),
        "clock_time": str(ev.get("clock_time", "")),
        "zone": str(ev.get("zone", "")),
        "motion_score_pct": float(ev.get("motion_score_pct", 0.0)),
        "objects": ", ".join(str(o) for o in objs) if objs else "None",
        "caption": str(ev.get("caption", "")),
    })
  return rows


def main() -> None:
  st.set_page_config(
      page_title="FlytBase Drone Security Analyst Agent",
      layout="wide",
  )
  st.title("Drone Security Analyst Agent")
  st.caption(
      "Real-time telemetry + keyframe VLM captioning + LangGraph stateful"
      " alerts + Qdrant frame indexing"
  )

  with st.sidebar:
    st.header("Pipeline Controls")
    uploaded_file = st.file_uploader("Upload Patrol MP4", type=["mp4"])
    is_uploaded = uploaded_file is not None
    video_path_str = st.text_input(
        "Video Path",
        value="data/sample_patrol.mp4",
        disabled=is_uploaded,
    )
    telemetry_path_str = st.text_input(
        "Telemetry Path",
        value="data/telemetry.json",
        disabled=is_uploaded,
    )

    if is_uploaded:
      active_video_path = _persist_uploaded_video(uploaded_file)
      st.caption(f"Using uploaded clip: `{uploaded_file.name}`")
    else:
      active_video_path = Path(video_path_str)

    video_info = get_video_info(active_video_path)
    clip_duration = float(video_info.get("duration_sec", 0.0))
    max_sec = max(1, int(math.ceil(clip_duration))) if clip_duration > 0 else 30

    if clip_duration > 0:
      st.caption(
          f"Clip: {video_info['width']}x{video_info['height']} @ "
          f"{video_info['fps']:.1f} FPS | Duration: {clip_duration:.1f}s"
      )
    else:
      st.warning(f"Video not found or unreadable: `{active_video_path}`")

    col_win1, col_win2 = st.columns(2)
    with col_win1:
      start_sec = st.number_input(
          "Start (sec)",
          min_value=0,
          max_value=max_sec,
          value=0,
          step=1,
      )
    with col_win2:
      end_sec = st.number_input(
          "End (sec)",
          min_value=int(start_sec),
          max_value=max_sec,
          value=max_sec,
          step=1,
      )

    motion_threshold = st.slider(
        "Motion Gate Threshold (%)",
        min_value=0.2,
        max_value=15.0,
        value=1.5,
        step=0.2,
    )
    max_frames = st.number_input(
        "Max Keyframes to Analyze", min_value=1, max_value=30, value=6
    )
    provider = st.selectbox(
        "VLM Provider", options=["cached_bakeoff", "gemini", "ollama"]
    )
    model_name = st.text_input(
        "Model Name",
        value=(
            "gemini-2.5-flash" if provider == "gemini" else "qwen2.5vl:7b"
        ),
        key=f"model_name_{provider}",
    )
    qa_model = st.text_input(
        "Local Q&A LLM (Ollama)",
        value="qwen2.5:7b",
        help="Used to synthesize follow-up Q&A answers from retrieved Qdrant frames.",
    )
    loiter_thresh = st.slider(
        "Loitering Frame Threshold", min_value=2, max_value=8, value=3
    )
    repeat_thresh = st.slider(
        "Repeat Sighting Threshold", min_value=2, max_value=6, value=2
    )
    cooldown_sec = st.slider(
        "Alert Cooldown (sec)", min_value=10, max_value=300, value=60
    )
    run_btn = st.button("Run Patrol Analysis", type="primary")

  if "pipeline_output" not in st.session_state:
    st.session_state.pipeline_output = None

  if run_btn:
    if not active_video_path.exists():
      st.error(f"Cannot run analysis: video file not found at `{active_video_path}`.")
      st.stop()

    telemetry_file = _ensure_synced_telemetry_path(
        telemetry_file=Path(telemetry_path_str),
        duration_sec=clip_duration if clip_duration > 0 else float(end_sec),
        is_uploaded=uploaded_file is not None,
    )

    keyframes = extract_keyframes(
        video_path=active_video_path,
        telemetry_path=telemetry_file,
        sample_fps=1.0,
        motion_threshold_pct=float(motion_threshold),
        max_keyframes=int(max_frames),
        include_first_frame=False,
        start_sec=float(start_sec),
        end_sec=float(end_sec),
    )
    if not keyframes:
      st.warning(
          f"No keyframes matched motion threshold ({motion_threshold}%) "
          f"in window {start_sec}s–{end_sec}s."
      )
      st.stop()

    agent = build_security_agent()
    state: AgentState = {
        "current_event": {},
        "event_log": [],
        "entity_tracker": {},
        "alerts": [],
        "last_alert_times": {},
        "loitering_frame_threshold": int(loiter_thresh),
        "repeat_entry_threshold": int(repeat_thresh),
        "alert_cooldown_sec": int(cooldown_sec),
    }

    frame_previews: dict[int, Any] = {}
    for kf in keyframes:
      frame_previews[kf["timestamp_sec"]] = cv2.cvtColor(
          kf["frame_bgr"], cv2.COLOR_BGR2RGB
      )

    processed_events: list[dict[str, Any]] = []
    if provider == "cached_bakeoff":
      cached = _load_cached_events(Path("docs/vlm_bakeoff_results.json"))
      cached_by_sec = {int(c["timestamp_sec"]): c for c in cached}
      for idx, kf in enumerate(keyframes):
        sec = int(kf["timestamp_sec"])
        matched = cached_by_sec.get(sec) or (
            cached[idx] if idx < len(cached) else None
        )
        if matched is not None:
          ev = dict(matched)
          ev["frame_id"] = kf["frame_id"]
          ev["timestamp_sec"] = sec
          ev["clock_time"] = kf["clock_time"]
          ev["zone"] = kf["zone"]
          ev["motion_score_pct"] = kf["motion_score_pct"]
          ev["telemetry"] = kf["telemetry"]
        else:
          ev = {
              "frame_id": kf["frame_id"],
              "timestamp_sec": sec,
              "clock_time": kf["clock_time"],
              "zone": kf["zone"],
              "motion_score_pct": kf["motion_score_pct"],
              "telemetry": kf["telemetry"],
              "objects": ["vehicle"],
              "activity": "moving along road",
              "caption": (
                  f"At {kf['clock_time']} in {kf['zone']}, motion detected"
                  f" ({kf['motion_score_pct']}%)."
              ),
              "confidence": 0.85,
          }
        state["current_event"] = ev
        state = agent.invoke(state)
        processed_events.append(ev)
    else:
      vlm = VLMClient(
          provider=provider,
          model=model_name,
          gemini_model=model_name,
      )
      progress_bar = st.progress(
          0.0, text=f"Analyzing {len(keyframes)} keyframes with {provider}..."
      )
      for idx, kf in enumerate(keyframes):
        progress_bar.progress(
            idx / max(len(keyframes), 1),
            text=(
                f"Analyzing frame {idx + 1}/{len(keyframes)} "
                f"(t={kf['timestamp_sec']}s) with {provider}:{model_name}..."
            ),
        )
        try:
          analysis = vlm.analyze_frame(kf["frame_bgr"], kf["telemetry"])
        except Exception as exc:
          progress_bar.empty()
          st.error(
              f"VLM analysis failed on frame t={kf['timestamp_sec']}s: {exc}"
          )
          st.stop()
        ev = {
            "frame_id": kf["frame_id"],
            "timestamp_sec": kf["timestamp_sec"],
            "clock_time": kf["clock_time"],
            "zone": kf["zone"],
            "motion_score_pct": kf["motion_score_pct"],
            "telemetry": kf["telemetry"],
            **analysis,
        }
        state["current_event"] = ev
        state = agent.invoke(state)
        processed_events.append(ev)
      progress_bar.empty()

    index_store = FrameIndexStore(collection_name="patrol_session")
    index_store.index_events(processed_events)
    summary = generate_one_sentence_summary(
        state["event_log"], state["alerts"]
    )

    st.session_state.pipeline_output = {
        "state": state,
        "events": processed_events,
        "previews": frame_previews,
        "index_store": index_store,
        "summary": summary,
        "video_path": str(active_video_path),
        "window": (int(start_sec), int(end_sec)),
    }

  out = st.session_state.pipeline_output
  if not out:
    if active_video_path.exists():
      st.subheader("Patrol Video Preview")
      st.video(str(active_video_path))
    st.info(
        "Configure parameters in the sidebar and click **Run Patrol Analysis**."
    )
    return

  state = out["state"]
  events = out["events"]
  previews = out["previews"]
  index_store = out["index_store"]
  summary = out["summary"]
  run_video_path = Path(out.get("video_path", str(active_video_path)))
  win_start, win_end = out.get("window", (0, max_sec))

  st.subheader("Executive Patrol Summary")
  st.success(summary)

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Keyframes Analyzed", len(events))
  m2.metric("Time Window", f"{win_start}s – {win_end}s")
  m3.metric("Security Alerts", len(state.get("alerts", [])))
  m4.metric("Tracked Entities", len(state.get("entity_tracker", {})))

  col_video, col_frame = st.columns([1.0, 1.2])

  with col_video:
    st.subheader("Full Patrol Video")
    if run_video_path.exists():
      st.video(str(run_video_path))
      st.caption(
          f"Source: `{run_video_path}` | Analyzed Window: `{win_start}s` to `{win_end}s`"
      )
    else:
      st.warning(f"Video file unavailable at `{run_video_path}`.")

  with col_frame:
    st.subheader("Individual Keyframe Inspection")
    if events:
      frame_labels = [
          (
              f"Frame {i + 1}/{len(events)} — t={e['timestamp_sec']}s | "
              f"{e['clock_time']} | {e['zone']} | "
              f"Motion: {e.get('motion_score_pct', 0.0):.2f}%"
          )
          for i, e in enumerate(events)
      ]
      selected_idx = st.selectbox(
          "Select Analyzed Frame",
          options=list(range(len(events))),
          format_func=lambda i: frame_labels[i],
      )
      ev = events[selected_idx]
      sec = ev["timestamp_sec"]
      if sec in previews:
        st.image(
            previews[sec],
            caption=(
                f"Analyzed Frame #{selected_idx + 1} | t={sec}s | "
                f"{ev['clock_time']} | Zone: {ev['zone']} | "
                f"Motion: {ev.get('motion_score_pct', 0.0):.2f}%"
            ),
            width="stretch",
        )
      st.write(
          f"**Motion Score:** {ev.get('motion_score_pct', 0.0):.2f}% | "
          f"**Time:** `t={sec}s` (`{ev['clock_time']}`) | "
          f"**Zone:** `{ev['zone']}`"
      )
      st.write("**Caption:**", ev.get("caption", ""))
      st.write("**Activity:**", ev.get("activity", "N/A"))
      st.write(
          "**Detected Security Entities:**",
          ", ".join(ev.get("objects", [])) or "None",
      )
      if "latency_ms" in ev:
        st.caption(
            f"VLM: `{ev.get('provider', '')}:{ev.get('model', '')}` | "
            f"Latency: `{ev.get('latency_ms')} ms` | "
            f"Confidence: `{ev.get('confidence', 0.0):.2f}`"
        )
      with st.expander("Frame Telemetry Details", expanded=False):
        st.json(ev.get("telemetry", {}))

  st.subheader("Analyzed Keyframes Overview")
  kf_rows = _build_keyframes_table_rows(events)
  st.dataframe(
      kf_rows,
      width="stretch",
      hide_index=True,
      column_config={
          "frame_num": st.column_config.NumberColumn("Frame #", width="small"),
          "timestamp_sec": st.column_config.NumberColumn("Time (s)", format="%d s", width="small"),
          "clock_time": st.column_config.TextColumn("Clock Time", width="small"),
          "zone": st.column_config.TextColumn("Zone", width="medium"),
          "motion_score_pct": st.column_config.NumberColumn("Motion (%)", format="%.2f%%", width="small"),
          "objects": st.column_config.TextColumn("Security Entities", width="medium"),
          "caption": st.column_config.TextColumn("VLM Caption", width="large"),
      },
  )

  col_alerts, col_entities = st.columns([1.0, 1.2])

  with col_alerts:
    st.subheader("Security Alerts")
    alerts = state.get("alerts", [])
    if alerts:
      for a in alerts:
        st.warning(
            f"**[{a['severity']}] {a['rule']}** @ {a['clock_time']}"
            f" ({a['zone']}): {a['message']}"
        )
    else:
      st.write("No alerts triggered in this run.")

  with col_entities:
    st.subheader("Tracked Entities")
    tracker = state.get("entity_tracker", {})
    if tracker:
      entity_rows = _build_tracked_entities_rows(tracker)
      st.dataframe(
          entity_rows,
          width="stretch",
          hide_index=True,
          column_config={
              "entity_key": st.column_config.TextColumn("Entity Key", width="medium"),
              "label": st.column_config.TextColumn("Observed Label", width="medium"),
              "zone": st.column_config.TextColumn("Last Zone", width="medium"),
              "last_clock_time": st.column_config.TextColumn("Last Clock Time", width="small"),
              "sighting_count": st.column_config.NumberColumn("Sightings", format="%d", width="small"),
              "consecutive_frames": st.column_config.NumberColumn("Consecutive", format="%d", width="small"),
              "first_seen_sec": st.column_config.NumberColumn("First Seen", format="%d s", width="small"),
              "last_seen_sec": st.column_config.NumberColumn("Last Seen", format="%d s", width="small"),
          },
      )
    else:
      st.write("No entities tracked yet.")

  st.divider()
  st.subheader("Follow-Up Q&A Over Indexed Frames")
  question = st.text_input(
      "Ask about objects, zones, or timestamps (e.g., 'show all vehicle events' or 'what happened at Main Gate?')"
  )
  if question:
    with st.spinner("Synthesizing answer from indexed patrol frames..."):
      qa_result = answer_followup_question(
          question,
          index_store,
          llm_model=qa_model,
      )
    st.markdown(qa_result["answer"])
    source = qa_result.get("synthesis_source", "fallback")
    st.caption(f"Answer synthesis: `{source}`")
    if qa_result.get("evidence"):
      with st.expander("Retrieved Evidence Frames", expanded=False):
        st.dataframe(
            [
                {
                    "timestamp_sec": m.get("timestamp_sec", 0),
                    "clock_time": m.get("clock_time", ""),
                    "zone": m.get("zone", ""),
                    "score": m.get("score", 0.0),
                    "caption": m.get("caption", ""),
                }
                for m in qa_result["evidence"]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "timestamp_sec": st.column_config.NumberColumn("Time (s)", format="%d s", width="small"),
                "clock_time": st.column_config.TextColumn("Clock Time", width="small"),
                "zone": st.column_config.TextColumn("Zone", width="medium"),
                "score": st.column_config.NumberColumn("Similarity", format="%.3f", width="small"),
                "caption": st.column_config.TextColumn("Caption", width="large"),
            },
        )


if __name__ == "__main__":
  main()
