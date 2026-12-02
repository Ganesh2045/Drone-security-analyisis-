# Testing & Validation Guide

This document details how the **FlytBase Drone Security Analyst Agent** is tested across stateful rule evaluation, vector indexing, dynamic video/telemetry inputs, provider resilience, and 100-frame scalability.

---

## 1. Test Suite Overview & How to Run

### Test & Benchmark Files
- **`tests/test_agent.py`** — Unit and integration tests covering:
  - `test_loitering_alert_and_cooldown_suppression`: Stateful entity tracking (`update_context_node`), consecutive-frame `LOITERING` rule triggering (`evaluate_rules_node`), after-hours severity escalation (`HIGH` between `00:00–05:59` and `22:00–23:59`), and per-entity/per-zone cooldown suppression (`alert_cooldown_sec`).
  - `test_repeat_vehicle_sighting_and_hybrid_search`: Cross-gap (`> 8s`) and cross-zone `REPEAT_VEHICLE` detection, `FrameIndexStore` Qdrant indexing, hybrid semantic + metadata follow-up Q&A (`answer_followup_question`), and 1-sentence executive summary formatting (`generate_one_sentence_summary`).
- **`tests/test_scalability.py`** — Performance & throughput test:
  - `test_100_frame_agent_and_indexing_throughput`: Runs 100 simulated patrol frames across `Main Gate`, `Perimeter North`, and `Garage` through the compiled LangGraph agent and `FrameIndexStore.index_events`, asserting total event log length (`100`) and `p95` per-frame agent latency (`< 250.0 ms`).
- **`scripts/vlm_bakeoff.py`** — Side-by-side VLM evaluation:
  - Extracts up to 8 motion-gated keyframes from `data/sample_patrol.mp4`, runs both `VLMClient(provider="ollama", model="qwen2.5vl:7b")` and `VLMClient(provider="gemini", gemini_model="gemini-2.5-flash")`, prints per-frame latency and captions side-by-side, and writes full results to `docs/vlm_bakeoff_results.json`.

### Exact Run Commands

Activate the project virtual environment and run the tests from the repository root:

```bash
source .venv/bin/activate

# Run full QA & scalability test suite (prints throughput & p95 latency)
python -m pytest -s
# Or, with PYTHONPATH set explicitly:
PYTHONPATH=. pytest -s
```

Run the VLM bake-off benchmark (requires `data/sample_patrol.mp4`, running Ollama with `qwen2.5vl:7b`, and `GEMINI_API_KEY` set in `.env`/shell):

```bash
python scripts/vlm_bakeoff.py
```

---

## 2. Validated Functional & Alert/Emergency Scenarios

### Loitering & After-Hours Escalation (`LOITERING`)
- **Rule Logic (`src/agent/graph.py`):**
  - `_normalize_entity` canonicalizes varied VLM person descriptions (e.g., `"person"`, `"man wearing sunglasses..."`, `"man carrying a box"`, `"person wearing dark clothing..."`) to the stable key `"person"` using `_PERSON_RE` while retaining the latest descriptive `label` in `entity_tracker`.
  - When the same canonical person is observed within a tight window (`0 <= gap_sec <= 5`), `consecutive_frames` increments once per frame (`seen_keys_this_frame` prevents double-counting within a single frame).
  - Once `consecutive_frames >= loitering_frame_threshold` (default `3`), `evaluate_rules_node` emits a `LOITERING` alert.
  - `_is_after_hours(clock_time)` escalates severity to **`HIGH`** during `00:00–05:59` and `22:00–23:59` (and **`MEDIUM`** otherwise).
- **Validated Behavior:**
  - In `test_loitering_alert_and_cooldown_suppression`, 4 consecutive frames (`00:01:00`–`00:01:03` at `Main Gate`) trigger a single `HIGH`-severity `LOITERING` alert on frame index `2` (3rd sighting), while frame index `3` is suppressed by cooldown.
  - Confirmed against real Ollama `qwen2.5vl:7b` outputs across `t=5s..9s` (`man wearing sunglasses...` → `man bending over...` → `man carrying a package` → `man carrying a box` → `person wearing dark clothing...`), yielding `consecutive_frames == 5` and triggering `[HIGH] LOITERING` at `t=7s` (`00:01:07`).

### Repeat Vehicle Sightings (`REPEAT_VEHICLE`)
- **Rule Logic (`src/agent/graph.py`):**
  - `_VEHICLE_RE` matches vehicle terms (`car`, `sedan`, `suv`, `truck`, `pickup`, `van`, `minivan`, `bus`, `motorcycle`, `scooter`, `vehicle`, plus common makes/models like `ford`, `f150`, `toyota`, `honda`, etc.) and trims trailing action/location phrases (`_VEHICLE_ACTION_TAIL_RE`) so `"silver car on the right side of the road"` normalizes cleanly to `"silver car"`.
  - `sighting_count` increments whenever a tracked entity reappears after a gap (`gap_sec > 8`) or transitions to a different zone (`rec["last_zone"] != zone`).
  - Once `sighting_count >= repeat_entry_threshold` (default `2`), `evaluate_rules_node` emits a `REPEAT_VEHICLE` alert (`MEDIUM` after-hours, `LOW` otherwise).
- **Validated Behavior:**
  - In `test_repeat_vehicle_sighting_and_hybrid_search`, a `"blue Ford F150"` observed at `t=1s` (`Main Gate`) and `t=16s` (`Garage`, `gap_sec = 15 > 8` and zone change) increments `sighting_count` to `2` and emits exactly `1` `REPEAT_VEHICLE` alert.

### Alert Cooldown / Anti-Spam Suppression
- **Rule Logic (`_should_emit_alert` in `src/agent/graph.py`):**
  - Cooldown keys are scoped by `f"{rule}:{entity_key}:{zone}"` in `last_alert_times`.
  - Subsequent triggers for the same `(rule, entity_key, zone)` tuple are suppressed while `(timestamp_sec - last_sec) < alert_cooldown_sec` (default `60s`).
- **Validated Behavior:**
  - Confirmed in `test_loitering_alert_and_cooldown_suppression` where frames `2` and `3` (`1s` apart) both satisfy `consecutive_frames >= 3`, yet only `1` alert is emitted under the `60s` cooldown.

### Hybrid Frame Indexing & Follow-Up Q&A
- **Indexing & Retrieval (`src/indexing/vector_store.py`, `src/agent/summarizer.py`):**
  - `FrameIndexStore` embeds `"{caption} | objects: ... | zone: ... | time: ..."` into a 128-dimensional deterministic vector and upserts points into Qdrant (`:memory:`) with structured payload metadata (`timestamp_sec`, `clock_time`, `zone`, `objects`, `objects_text`, `caption`, `has_alert`).
  - `answer_followup_question` extracts optional `zone` and `object_keyword` filters from the question, runs `index_store.query(...)` (falling back to unfiltered semantic search if strict filtering returns no hits), synthesizes a grounded answer via local Ollama (`qwen2.5:7b` / auto-resolved `qwen2.5:7b-instruct`), and falls back to structured markdown bullets (`_format_fallback_answer`) if Ollama is unavailable.
  - `generate_one_sentence_summary` produces a single-sentence executive summary counting vehicle frames, person frames, zones covered, and alerts triggered.
- **Validated Behavior:**
  - Verified in `test_repeat_vehicle_sighting_and_hybrid_search`, live Ollama Q&A checks (`synthesis_source: "ollama:qwen2.5:7b-instruct"`), unreachable-endpoint fallback checks (`synthesis_source: "fallback"`), and Streamlit `AppTest` end-to-end Q&A runs.

---

## 3. Dynamic Inputs & Operational Edge Cases

### Custom `.mp4` Upload & Time Windowing (`[start_sec, end_sec]`)
- **Uploaded Clips (`app.py`, `src/vision/extractor.py`):**
  - Uploading an `.mp4` via `st.file_uploader("Upload Patrol MP4", type=["mp4"])` persists it to `data/uploaded_patrol.mp4` and disables the sidebar **Video Path** and **Telemetry Path** inputs (`disabled=is_uploaded`).
  - `_ensure_synced_telemetry_path` and `sync_telemetry_for_duration` automatically generate per-second telemetry (`data/uploaded_telemetry.json`) covering `[0, ceil(duration_sec))` when an uploaded clip has no matching telemetry or exceeds existing telemetry length.
- **Full-Window Top-K Motion Extraction:**
  - `get_video_info` inspects FPS, frame count, resolution, and duration so `Start (sec)` and `End (sec)` inputs clamp safely to `[0, max_sec]`.
  - `extract_keyframes(..., start_sec=..., end_sec=..., include_first_frame=False)` seeks to `start_sec`, stops once `sec > end_sec`, evaluates motion across the **entire** window instead of breaking on the first `max_keyframes` hits, selects the top `max_keyframes` frames by `motion_score_pct`, and sorts results by `timestamp_sec` ascending.
  - Validated on `data/sample_patrol.mp4` (`[0..30]` and `[10..25]`) and custom uploaded surveillance clips (`1280x720 @ 24.0 FPS`).

### UI Threshold & Provider Controls
- All sidebar controls (`Motion Gate Threshold (%)`, `Max Keyframes to Analyze`, `VLM Provider`, `Model Name`, `Local Q&A LLM (Ollama)`, `Loitering Frame Threshold`, `Repeat Sighting Threshold`, `Alert Cooldown (sec)`) dynamically govern each analysis run.
- **Provider Isolation & Configuration:**
  - `Model Name` uses a provider-scoped widget key (`key=f"model_name_{provider}"`) so switching between `gemini` (`gemini-2.5-flash`) and `ollama` (`qwen2.5vl:7b`) never leaks the previous provider's model name.
  - **`cached_bakeoff`**: Uses pre-recorded benchmark outputs from `docs/vlm_bakeoff_results.json` with zero network/API dependencies.
  - **`gemini`**: Uses `gemini-2.5-flash` via `google-genai` (`HttpOptions(api_version="v1beta")`, `response_mime_type="application/json"`) with exponential backoff retries (`15s`, `30s`) on HTTP `429`.
  - **`ollama`**: Uses `qwen2.5vl:7b` with `"num_ctx": 8192`, `"temperature": 0.1`, `"format": "json"`, and `1280px` max-edge resizing (`_resize_for_vlm`) to prevent `exceed_context_size_error` on 4K frames and reduce latency from `~60–85s` down to `~5–27s` per frame.
  - Both live providers enforce security-only entity extraction and strip environmental filler (`trees`, `greenery`, `sky`, `road markings`, `fences`, `streetlights`) in `_parse_vlm_json`.

### Environment & Service Resilience
- **Offline / Error Handling:**
  - `VLMClient._call_ollama` catches `httpx.ConnectError`, `httpx.TimeoutException`, HTTP `>= 400` responses, and empty `message.content`, raising clear diagnostics surfaced in Streamlit via `st.error(...)` and `st.stop()`.
  - `_parse_vlm_json` safely handles markdown fences, malformed JSON blocks, non-dict responses, and invalid `confidence` values.
  - `answer_followup_question` catches `httpx.HTTPError` / malformed responses and returns a readable markdown evidence fallback without breaking the dashboard.
- **Environment Hygiene:**
  - OpenCV (`cv2`), LangGraph, Qdrant, and Streamlit execute inside `.venv` (`python -m ...`), and `.env` (containing `GEMINI_API_KEY`) is excluded from Git via `.gitignore`.

---

## 4. Scalability & Performance Validation

### Methodology (`tests/test_scalability.py`)
`test_100_frame_agent_and_indexing_throughput` simulates a continuous 100-frame patrol across 3 alternating zones (`Main Gate`, `Perimeter North`, `Garage`), alternating `"silver sedan"` and `"person"` detections every frame:
1. Measures per-frame LangGraph invocation latency (`agent.invoke(state)`) across all 100 frames.
2. Indexes all 100 events into Qdrant (`FrameIndexStore.index_events`).
3. Computes total elapsed time (`total_elapsed_s`), aggregate throughput (`frames/s`), and `p95` per-frame agent latency (`np.percentile(latencies_ms, 95)`), asserting `len(state["event_log"]) == 100` and `p95_ms < 250.0`.

### Observed Baseline & Interpreting Results
On the reference development machine (Apple Silicon, `.venv` Python 3.14), `python -m pytest -s` observed:
- `100-frame stress test -> total=0.061s, throughput=1644.7 frames/s, p95_agent_latency=0.56ms`

When running on your own hardware:
- **`p95_agent_latency` well below `250.0 ms`** confirms the LangGraph state transitions, entity normalization, cooldown checks, and Qdrant indexing add negligible overhead compared to VLM inference latency (hundreds of milliseconds for cloud Gemini vs. seconds per frame for local Ollama).
- Because `test_scalability.py` isolates the stateful agent + Qdrant indexing layer from external VLM network calls, throughput numbers reflect CPU/memory performance consistently across machines.
