from __future__ import annotations

from src.agent.graph import build_security_agent
from src.agent.state import AgentState
from src.agent.summarizer import (
    answer_followup_question,
    generate_one_sentence_summary,
)
from src.indexing.vector_store import FrameIndexStore


def _base_state() -> AgentState:
  return {
      "current_event": {},
      "event_log": [],
      "entity_tracker": {},
      "alerts": [],
      "last_alert_times": {},
      "loitering_frame_threshold": 3,
      "repeat_entry_threshold": 2,
      "alert_cooldown_sec": 60,
  }


def test_loitering_alert_and_cooldown_suppression():
  agent = build_security_agent()
  state = _base_state()

  # 4 consecutive frames of a person at Main Gate after midnight (00:01:00..00:01:03)
  for sec in range(4):
    state["current_event"] = {
        "frame_id": sec,
        "timestamp_sec": sec,
        "clock_time": f"00:01:{sec:02d}",
        "zone": "Main Gate",
        "objects": ["person"],
        "activity": "standing near main gate",
        "caption": f"Person standing near Main Gate at 00:01:{sec:02d}.",
        "confidence": 0.9,
    }
    state = agent.invoke(state)

  loiter_alerts = [a for a in state["alerts"] if a["rule"] == "LOITERING"]
  # Threshold is 3 consecutive frames -> triggers on frame index 2 (3rd sighting),
  # and frame index 3 is suppressed by the 60s cooldown window.
  assert len(loiter_alerts) == 1
  assert loiter_alerts[0]["severity"] == "HIGH"
  assert loiter_alerts[0]["zone"] == "Main Gate"


def test_repeat_vehicle_sighting_and_hybrid_search():
  agent = build_security_agent()
  state = _base_state()

  events = [
      {
          "frame_id": 1,
          "timestamp_sec": 1,
          "clock_time": "00:01:01",
          "zone": "Main Gate",
          "objects": ["blue Ford F150"],
          "activity": "entering main gate",
          "caption": "Blue Ford F150 entering Main Gate at 00:01:01.",
          "confidence": 0.95,
      },
      # Gap of 15s (> 8s) -> counts as a repeat sighting
      {
          "frame_id": 16,
          "timestamp_sec": 16,
          "clock_time": "00:01:16",
          "zone": "Garage",
          "objects": ["blue Ford F150"],
          "activity": "parked by garage",
          "caption": "Blue Ford F150 spotted near Garage at 00:01:16.",
          "confidence": 0.94,
      },
  ]

  for ev in events:
    state["current_event"] = ev
    state = agent.invoke(state)

  repeat_alerts = [
      a for a in state["alerts"] if a["rule"] == "REPEAT_VEHICLE"
  ]
  assert len(repeat_alerts) == 1

  store = FrameIndexStore(collection_name="test_frames")
  indexed_count = store.index_events(events)
  assert indexed_count == 2

  qa = answer_followup_question("show all truck or Ford events", store)
  assert len(qa["evidence"]) >= 1
  summary = generate_one_sentence_summary(state["event_log"], state["alerts"])
  assert summary.endswith(".")