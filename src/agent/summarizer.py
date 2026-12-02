from __future__ import annotations

import os
import re
from typing import Any

import httpx

from src.indexing.vector_store import FrameIndexStore

DEFAULT_QA_MODEL = os.getenv("OLLAMA_QA_MODEL", "qwen2.5:7b")
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def _format_fallback_answer(
    matches: list[dict[str, Any]],
    note: str | None = None,
) -> str:
  """Render retrieved frame evidence as clean readable markdown bullets."""
  lines = [f"Found **{len(matches)}** relevant frame(s) in the patrol log:"]
  for m in matches:
    sec = m.get("timestamp_sec", 0)
    clock = m.get("clock_time", "00:01:00")
    zone = m.get("zone", "Unknown")
    objs = ", ".join(m.get("objects") or [])
    caption = str(m.get("caption", "")).strip()
    obj_suffix = f" *(Objects: {objs})*" if objs else ""
    lines.append(f"- **{clock}** (`t={sec}s`, **{zone}**): {caption}{obj_suffix}")
  if note:
    lines.append(f"\n*({note})*")
  return "\n".join(lines)


def _resolve_qa_model(
    client: httpx.Client,
    base_url: str,
    requested_model: str,
) -> str:
  """Resolve requested Ollama model, matching installed variants if exact tag is missing."""
  try:
    tags_resp = client.get(f"{base_url}/api/tags")
    if tags_resp.status_code >= 400:
      return requested_model
    names = [
        str(m.get("name", ""))
        for m in tags_resp.json().get("models", [])
        if m.get("name")
    ]
  except httpx.HTTPError:
    return requested_model

  if not names or requested_model in names:
    return requested_model

  prefix = requested_model.split(":")[0]
  for candidate in names:
    if candidate.startswith(requested_model) or (
        candidate.startswith(prefix + ":") and "vl" not in candidate
    ):
      return candidate
  for candidate in names:
    if "embed" not in candidate and "vl" not in candidate:
      return candidate
  return requested_model


def _synthesize_with_ollama(
    question: str,
    matches: list[dict[str, Any]],
    model: str,
    ollama_base_url: str,
) -> tuple[str, str] | None:
  """Synthesize a concise, grounded Q&A answer using a local Ollama LLM."""
  evidence_lines: list[str] = []
  for m in matches:
    sec = m.get("timestamp_sec", 0)
    clock = m.get("clock_time", "00:01:00")
    zone = m.get("zone", "Unknown")
    objs = ", ".join(m.get("objects") or []) or "None"
    caption = str(m.get("caption", "")).strip()
    evidence_lines.append(
        f"- Clock: {clock} (t={sec}s) | Zone: {zone} | Objects: {objs} | Observation: {caption}"
    )

  system_prompt = (
      "You are a concise drone security analyst assistant. "
      "Answer the operator's follow-up question directly and clearly using ONLY "
      "the retrieved patrol frame evidence provided. Always cite exact clock "
      "timestamps (HH:MM:SS) and zone names from the evidence. Use short "
      "bullet points or 1-3 clear sentences. Do not invent details not in the evidence."
  )
  user_prompt = (
      f"Question: {question}\n\n"
      "Retrieved Patrol Evidence:\n"
      + "\n".join(evidence_lines)
      + "\n\nProvide a concise, well-structured answer grounded in these frames."
  )

  base_url = ollama_base_url.rstrip("/")
  try:
    with httpx.Client(timeout=45.0) as client:
      active_model = _resolve_qa_model(client, base_url, model)
      payload = {
          "model": active_model,
          "stream": False,
          "options": {"temperature": 0.1, "num_ctx": 4096},
          "messages": [
              {"role": "system", "content": system_prompt},
              {"role": "user", "content": user_prompt},
          ],
      }
      resp = client.post(f"{base_url}/api/chat", json=payload)
      if resp.status_code >= 400:
        return None
      content = str(resp.json().get("message", {}).get("content", "")).strip()
      if not content:
        return None
      return content, active_model
  except (httpx.HTTPError, ValueError, KeyError):
    return None


def generate_one_sentence_summary(
    event_log: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> str:
  """Produce a single-sentence executive summary of the patrol run."""
  if not event_log:
    return "No patrol frames were analyzed during this monitoring window."

  start_time = event_log[0].get("clock_time", "00:01:00")
  end_time = event_log[-1].get("clock_time", start_time)
  zones = list(
      dict.fromkeys(
          str(ev.get("zone", "Unknown")) for ev in event_log if ev.get("zone")
      )
  )
  zones_str = ", ".join(zones) if zones else "monitored property zones"

  vehicle_re = re.compile(
      r"\b(?:car|sedan|van|minivan|truck|pickup|suv|bus|motorcycle|vehicle|ford|f150)s?\b"
  )
  person_re = re.compile(
      r"\b(?:person|people|pedestrian|human|individual|man|woman|male|female|guy|intruder|suspect)s?\b"
  )

  vehicle_count = 0
  person_count = 0
  for ev in event_log:
    objs = " ".join(str(o).lower() for o in (ev.get("objects") or []))
    if vehicle_re.search(objs):
      vehicle_count += 1
    if person_re.search(objs):
      person_count += 1

  alert_part = (
      f"triggering {len(alerts)} security alert(s) ({alerts[0].get('rule', 'ALERT')})"
      if alerts
      else "with no high-priority security alerts triggered"
  )

  return (
      f"Between {start_time} and {end_time} across {zones_str}, the drone "
      f"analyzed {len(event_log)} keyframes—observing vehicle activity in "
      f"{vehicle_count} frame(s) and person activity in {person_count} frame(s)—"
      f"{alert_part}."
  )


def answer_followup_question(
    question: str,
    index_store: FrameIndexStore,
    top_k: int = 4,
    llm_model: str | None = None,
    ollama_base_url: str = DEFAULT_OLLAMA_URL,
    use_local_llm: bool = True,
) -> dict[str, Any]:
  """Answer follow-up queries over indexed frames with local Ollama LLM synthesis."""
  q_lower = question.lower()
  object_kw: str | None = None
  for candidate in (
      "truck",
      "van",
      "minivan",
      "sedan",
      "car",
      "person",
      "pedestrian",
      "bag",
      "backpack",
  ):
    if candidate in q_lower:
      object_kw = candidate
      break

  zone_filter: str | None = None
  for z in ("Main Gate", "Perimeter North", "Garage"):
    if z.lower() in q_lower:
      zone_filter = z
      break

  matches = index_store.query(
      question=question,
      zone=zone_filter,
      object_keyword=object_kw,
      top_k=top_k,
  )
  if not matches and (zone_filter or object_kw):
    # Fallback to pure semantic search if strict filter was too narrow
    matches = index_store.query(question=question, top_k=top_k)

  if not matches:
    return {
        "answer": "No matching indexed frames were found for that query.",
        "evidence": [],
        "synthesis_source": "none",
    }

  model_name = (llm_model or DEFAULT_QA_MODEL).strip()
  if use_local_llm:
    synthesized = _synthesize_with_ollama(
        question=question,
        matches=matches,
        model=model_name,
        ollama_base_url=ollama_base_url,
    )
    if synthesized is not None:
      answer_text, active_model = synthesized
      return {
          "answer": answer_text,
          "evidence": matches,
          "synthesis_source": f"ollama:{active_model}",
      }

  return {
      "answer": _format_fallback_answer(
          matches,
          note="Local Ollama Q&A model unavailable; showing structured evidence fallback.",
      ),
      "evidence": matches,
      "synthesis_source": "fallback",
  }