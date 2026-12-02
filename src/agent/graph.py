from __future__ import annotations

import re
from typing import Any

from langgraph.graph import END, START, StateGraph
from src.agent.state import AgentState, AlertEvent, EntityRecord


_PERSON_RE = re.compile(
    r"\b(?:person|people|pedestrian|human|individual|man|woman|male|female|guy|boy|girl|intruder|suspect|driver|visitor)s?\b"
)
_VEHICLE_RE = re.compile(
    r"\b(?:car|sedan|suv|truck|pickup|van|minivan|bus|motorcycle|scooter|vehicle|ford|f150|toyota|honda|nissan|chevrolet|bmw|audi|mercedes|hyundai|kia|tesla)s?\b"
)
_VEHICLE_ACTION_TAIL_RE = re.compile(
    r"\b(?:on the|in the|at the|near the|driving|moving|parked|stopped|entering|exiting|traveling|heading)\b.*$"
)


def _normalize_entity(obj_label: str) -> str:
  """Canonicalize descriptive VLM object labels into stable tracking keys."""
  base = re.sub(r"\(.*?\)", "", obj_label).strip().lower()
  base = re.sub(r"\s+", " ", base)
  if not base:
    return ""
  if _PERSON_RE.search(base):
    return "person"
  if _VEHICLE_RE.search(base):
    trimmed = _VEHICLE_ACTION_TAIL_RE.sub("", base).strip(" ,.-")
    return trimmed or base
  return base


def _is_after_hours(clock_time: str) -> bool:
  """Treat 00:00-05:59 and 22:00-23:59 as after-hours security window."""
  try:
    hour = int(clock_time.split(":")[0])
    return hour < 6 or hour >= 22
  except (ValueError, IndexError):
    return False


def _should_emit_alert(
    state: AgentState,
    alert_key: str,
    timestamp_sec: int,
) -> bool:
  cooldown = state.get("alert_cooldown_sec", 60)
  last_sec = state.get("last_alert_times", {}).get(alert_key)
  if last_sec is None:
    return True
  return (timestamp_sec - last_sec) >= cooldown


def update_context_node(state: AgentState) -> dict[str, Any]:
  """Update entity tracker and event history with the latest VLM frame observation."""
  ev = dict(state["current_event"])
  sec = int(ev.get("timestamp_sec", 0))
  clock_time = str(ev.get("clock_time", "00:01:00"))
  zone = str(ev.get("zone", "Main Gate"))
  raw_objects = ev.get("objects", []) or []

  tracker: dict[str, EntityRecord] = {
      k: dict(v) for k, v in state.get("entity_tracker", {}).items()
  }
  seen_keys_this_frame: set[str] = set()

  for raw_obj in raw_objects:
    key = _normalize_entity(str(raw_obj))
    if not key or len(key) < 2 or key in seen_keys_this_frame:
      continue
    seen_keys_this_frame.add(key)

    if key in tracker:
      rec = tracker[key]
      gap_sec = sec - rec["last_seen_sec"]
      # Count consecutive sightings if seen within a tight window (<= 5s)
      consecutive = (
          rec["consecutive_frames"] + 1 if 0 <= gap_sec <= 5 else 1
      )
      # Increment visit count if reappearing after a gap (> 8s) or in a new zone
      visit_inc = (
          1 if (gap_sec > 8 or rec["last_zone"] != zone) else 0
      )
      tracker[key] = {
          "entity_key": key,
          "label": str(raw_obj).strip(),
          "first_seen_sec": rec["first_seen_sec"],
          "last_seen_sec": sec,
          "last_clock_time": clock_time,
          "last_zone": zone,
          "sighting_count": rec["sighting_count"] + visit_inc,
          "consecutive_frames": consecutive,
      }
    else:
      tracker[key] = {
          "entity_key": key,
          "label": str(raw_obj).strip(),
          "first_seen_sec": sec,
          "last_seen_sec": sec,
          "last_clock_time": clock_time,
          "last_zone": zone,
          "sighting_count": 1,
          "consecutive_frames": 1,
      }

  # Reset consecutive_frames for entities not seen in this frame
  for key, rec in tracker.items():
    if key not in seen_keys_this_frame:
      rec["consecutive_frames"] = 0

  updated_log = list(state.get("event_log", [])) + [ev]
  return {
      "event_log": updated_log,
      "entity_tracker": tracker,
  }


def evaluate_rules_node(state: AgentState) -> dict[str, Any]:
  """Evaluate loitering, repeat vehicle sightings, and after-hours anomalies."""
  ev = state["current_event"]
  sec = int(ev.get("timestamp_sec", 0))
  clock_time = str(ev.get("clock_time", "00:01:00"))
  zone = str(ev.get("zone", "Main Gate"))
  raw_objects = ev.get("objects", []) or []
  after_hours = _is_after_hours(clock_time)

  loiter_thresh = state.get("loitering_frame_threshold", 3)
  repeat_thresh = state.get("repeat_entry_threshold", 2)

  tracker = state.get("entity_tracker", {})
  new_alerts: list[AlertEvent] = []
  updated_alert_times = dict(state.get("last_alert_times", {}))
  evaluated_keys: set[str] = set()

  for raw_obj in raw_objects:
    key = _normalize_entity(str(raw_obj))
    if not key or key in evaluated_keys:
      continue
    evaluated_keys.add(key)
    rec = tracker.get(key)
    if not rec:
      continue

    is_person = key == "person" or bool(_PERSON_RE.search(key))
    is_vehicle = bool(_VEHICLE_RE.search(key))

    # Rule 1: Person loitering in same zone across N consecutive frames
    if is_person and rec["consecutive_frames"] >= loiter_thresh:
      rule = "LOITERING"
      alert_key = f"{rule}:{key}:{zone}"
      if _should_emit_alert(state, alert_key, sec):
        sev = "HIGH" if after_hours else "MEDIUM"
        suffix = " during after-hours window" if after_hours else ""
        new_alerts.append({
            "timestamp_sec": sec,
            "clock_time": clock_time,
            "zone": zone,
            "rule": rule,
            "severity": sev,
            "message": (
                f"Person loitering at {zone} ({rec['consecutive_frames']} "
                f"consecutive observations{suffix}) at {clock_time}."
            ),
            "objects": [str(raw_obj)],
        })
        updated_alert_times[alert_key] = sec

    # Rule 2: Repeat vehicle presence / entry
    if is_vehicle and rec["sighting_count"] >= repeat_thresh:
      rule = "REPEAT_VEHICLE"
      alert_key = f"{rule}:{key}:{zone}"
      if _should_emit_alert(state, alert_key, sec):
        sev = "MEDIUM" if after_hours else "LOW"
        new_alerts.append({
            "timestamp_sec": sec,
            "clock_time": clock_time,
            "zone": zone,
            "rule": rule,
            "severity": sev,
            "message": (
                f"Repeat vehicle sighting: '{rec['label']}' observed "
                f"{rec['sighting_count']} times near {zone} at {clock_time}."
            ),
            "objects": [str(raw_obj)],
        })
        updated_alert_times[alert_key] = sec

  return {
      "alerts": list(state.get("alerts", [])) + new_alerts,
      "last_alert_times": updated_alert_times,
  }


def build_security_agent():
  """Compile the LangGraph stateful security analysis workflow."""
  graph = StateGraph(AgentState)
  graph.add_node("update_context", update_context_node)
  graph.add_node("evaluate_rules", evaluate_rules_node)

  graph.add_edge(START, "update_context")
  graph.add_edge("update_context", "evaluate_rules")
  graph.add_edge("evaluate_rules", END)
  return graph.compile()