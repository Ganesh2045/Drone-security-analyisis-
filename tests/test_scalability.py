from __future__ import annotations

import time

import numpy as np
from src.agent.graph import build_security_agent
from src.agent.state import AgentState
from src.indexing.vector_store import FrameIndexStore


def test_100_frame_agent_and_indexing_throughput():
  agent = build_security_agent()
  store = FrameIndexStore(collection_name="scalability_test")

  state: AgentState = {
      "current_event": {},
      "event_log": [],
      "entity_tracker": {},
      "alerts": [],
      "last_alert_times": {},
      "loitering_frame_threshold": 3,
      "repeat_entry_threshold": 2,
      "alert_cooldown_sec": 60,
  }

  zones = ["Main Gate", "Perimeter North", "Garage"]
  latencies_ms: list[float] = []
  batch_events = []

  t_start = time.perf_counter()
  for i in range(100):
    t0 = time.perf_counter()
    zone = zones[i % len(zones)]
    ev = {
        "frame_id": i,
        "timestamp_sec": i,
        "clock_time": f"00:{1 + (i // 60):02d}:{i % 60:02d}",
        "zone": zone,
        "objects": ["silver sedan"] if i % 2 == 0 else ["person"],
        "activity": "patrol observation",
        "caption": f"Frame {i} at {zone} showing monitored activity.",
        "confidence": 0.88,
    }
    state["current_event"] = ev
    state = agent.invoke(state)
    batch_events.append(ev)
    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

  store.index_events(batch_events)
  total_elapsed_s = time.perf_counter() - t_start

  p95_ms = float(np.percentile(latencies_ms, 95))
  throughput_fps = 100.0 / max(total_elapsed_s, 1e-6)

  print(
      f"\n100-frame stress test -> total={total_elapsed_s:.3f}s, "
      f"throughput={throughput_fps:.1f} frames/s, p95_agent_latency={p95_ms:.2f}ms"
  )
  assert len(state["event_log"]) == 100
  assert p95_ms < 250.0