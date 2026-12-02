from __future__ import annotations

from typing import Any, TypedDict


class EntityRecord(TypedDict):
  entity_key: str
  label: str
  first_seen_sec: int
  last_seen_sec: int
  last_clock_time: str
  last_zone: str
  sighting_count: int
  consecutive_frames: int


class AlertEvent(TypedDict):
  timestamp_sec: int
  clock_time: str
  zone: str
  rule: str
  severity: str
  message: str
  objects: list[str]


class AgentState(TypedDict):
  # Current incoming frame + VLM analysis
  current_event: dict[str, Any]
  # Running history & entity tracking
  event_log: list[dict[str, Any]]
  entity_tracker: dict[str, EntityRecord]
  # Alerts emitted & cooldown map: {f"{rule}:{entity_key}:{zone}": last_alert_sec}
  alerts: list[AlertEvent]
  last_alert_times: dict[str, int]
  # Config thresholds
  loitering_frame_threshold: int
  repeat_entry_threshold: int
  alert_cooldown_sec: int