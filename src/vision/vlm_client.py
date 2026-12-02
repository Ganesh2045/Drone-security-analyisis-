from __future__ import annotations

import base64
import json
import os
import re
import time
from typing import Any

import cv2
import httpx
import numpy as np

SYSTEM_PROMPT = """You are a drone security vision analyst monitoring a fixed property.
Analyze the provided drone video frame and telemetry context strictly for security-relevant entities and events.

Focus ONLY on:
- People / pedestrians (clothing, actions such as walking, standing, loitering, entering, exiting)
- Vehicles (type, color, make/model, license plate if legible, and whether moving, stopped, or parked)
- Unattended bags, packages, or suspicious objects left behind
- Security-relevant actions (entry, exit, parking, loitering, perimeter approach) and zone context

Explicitly IGNORE non-security background and environmental details unless directly involved in a security event:
- Greenery, trees, bushes, grass, foliage, vegetation
- Weather, climate, sky, clouds, overcast conditions, lighting
- Road markings, traffic arrows, crosswalks, sidewalks, fences, streetlights, road signs, utility/power poles, bridges, and distant scenery

If no people, vehicles, or suspicious items are visible, return `"objects": []` and state that no security-relevant entities are present.
Return ONLY valid JSON with this exact schema:
{
  "objects": ["list of visible people, vehicles (type/color/make/plate if legible), or unattended bags/objects"],
  "activity": "concise security-focused description of entry, exit, parking, movement, or loitering",
  "caption": "one clear security sentence stating what person/vehicle/object is doing, in which zone, and at what clock time",
  "confidence": 0.0
}
Do not include markdown fences or extra commentary."""

_SECURITY_ENTITY_KEYWORDS: tuple[str, ...] = (
    "person",
    "pedestrian",
    "human",
    "individual",
    "man",
    "woman",
    "guard",
    "driver",
    "car",
    "sedan",
    "suv",
    "truck",
    "van",
    "minivan",
    "bus",
    "motorcycle",
    "scooter",
    "bike",
    "bicycle",
    "vehicle",
    "bag",
    "backpack",
    "suitcase",
    "package",
    "parcel",
    "box",
    "luggage",
    "plate",
    "drone",
)

_FILLER_OBJECT_PATTERNS: tuple[str, ...] = (
    "greenery",
    "tree",
    "bush",
    "foliage",
    "vegetation",
    "grass",
    "shrub",
    "plant",
    "sky",
    "weather",
    "climate",
    "cloud",
    "overcast",
    "road marking",
    "lane marking",
    "crosswalk",
    "arrow",
    "fence",
    "street light",
    "streetlight",
    "lamp post",
    "road sign",
    "traffic sign",
    "banner",
    "utility pole",
    "power pole",
    "transmission tower",
    "power line",
    "sidewalk",
    "pavement",
    "asphalt",
    "scenery",
    "bridge",
    "overpass",
    "gantry",
)


_SECURITY_ENTITY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in _SECURITY_ENTITY_KEYWORDS) + r")s?\b"
)


def _is_filler_object(label: str) -> bool:
  """Return True if label is purely environmental/scenery filler."""
  low = label.lower().strip()
  if not low:
    return True
  if _SECURITY_ENTITY_RE.search(low):
    return False
  return any(filler in low for filler in _FILLER_OBJECT_PATTERNS)


def _resize_for_vlm(frame_bgr: np.ndarray, max_dim: int) -> np.ndarray:
  """Downscale oversized frames so longest edge <= max_dim while preserving aspect."""
  if max_dim <= 0:
    return frame_bgr
  height, width = frame_bgr.shape[:2]
  longest = max(height, width)
  if longest <= max_dim:
    return frame_bgr
  scale = max_dim / float(longest)
  new_w = max(1, int(round(width * scale)))
  new_h = max(1, int(round(height * scale)))
  return cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _encode_jpeg_base64(
    frame_bgr: np.ndarray,
    quality: int = 85,
    max_dim: int | None = None,
) -> str:
  if max_dim is not None:
    frame_bgr = _resize_for_vlm(frame_bgr, max_dim)
  success, buf = cv2.imencode(
      ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
  )
  assert success, "Failed to encode frame as JPEG"
  return base64.b64encode(buf.tobytes()).decode("utf-8")


def _parse_vlm_json(
    raw_text: str, clock_time: str, zone: str
) -> dict[str, Any]:
  cleaned = re.sub(r"```(?:json)?|```", "", raw_text).strip()
  data: Any = None
  try:
    data = json.loads(cleaned)
  except json.JSONDecodeError:
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
      try:
        data = json.loads(match.group(0))
      except json.JSONDecodeError:
        data = None

  if not isinstance(data, dict):
    data = {
        "objects": [],
        "activity": "unparsed visual observation",
        "caption": f"At {clock_time} in {zone}: {cleaned[:200]}",
        "confidence": 0.5,
    }

  objects = data.get("objects", [])
  if not isinstance(objects, list):
    objects = [str(objects)]
  cleaned_objects = [
      str(o).strip()
      for o in objects
      if str(o).strip() and not _is_filler_object(str(o))
  ]

  raw_conf = data.get("confidence", 0.8)
  try:
    confidence = float(raw_conf) if raw_conf is not None else 0.8
  except (TypeError, ValueError):
    confidence = 0.8

  return {
      "objects": cleaned_objects,
      "activity": str(data.get("activity", "observed activity")).strip(),
      "caption": str(
          data.get("caption", f"Activity observed at {clock_time} in {zone}.")
      ).strip(),
      "confidence": confidence,
  }


class VLMClient:
  """Unified VLM wrapper supporting local Ollama vision models and Gemini."""

  def __init__(
      self,
      provider: str = "ollama",
      model: str = "qwen2.5vl:7b",
      ollama_base_url: str = "http://localhost:11434",
      gemini_model: str = "gemini-2.5-flash",
      ollama_max_dim: int = 1280,
  ) -> None:
    self.provider = provider.lower().strip()
    self.model = model
    self.ollama_base_url = ollama_base_url.rstrip("/")
    self.gemini_model = gemini_model
    self.ollama_max_dim = ollama_max_dim

  def analyze_frame(
      self,
      frame_bgr: np.ndarray,
      telemetry: dict[str, Any],
  ) -> dict[str, Any]:
    start = time.perf_counter()
    clock_time = telemetry.get("clock_time", "00:01:00")
    zone = telemetry.get("zone", "Main Gate")
    altitude_m = telemetry.get("altitude_m", 30.0)
    status = telemetry.get("status", "PATROLLING")

    user_prompt = (
        f"Telemetry -> Time: {clock_time}, Zone: {zone}, "
        f"Altitude: {altitude_m}m, Status: {status}. "
        "Report ONLY security-relevant entities (people/pedestrians, vehicles with "
        "type/color/make/plate if legible, bags/objects left behind, and "
        "entry/exit/parking/loitering actions in this zone). Ignore greenery, "
        "trees, bushes, weather/sky, road markings, fences, streetlights, utility "
        "poles, and distant scenery."
    )

    if self.provider == "gemini":
      parsed = self._call_gemini(frame_bgr, user_prompt, clock_time, zone)
      active_model = self.gemini_model
    else:
      parsed = self._call_ollama(frame_bgr, user_prompt, clock_time, zone)
      active_model = self.model

    latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
    parsed["provider"] = self.provider
    parsed["model"] = active_model
    parsed["latency_ms"] = latency_ms
    return parsed

  def _call_ollama(
      self,
      frame_bgr: np.ndarray,
      user_prompt: str,
      clock_time: str,
      zone: str,
  ) -> dict[str, Any]:
    b64_img = _encode_jpeg_base64(
        frame_bgr, quality=85, max_dim=self.ollama_max_dim
    )
    payload = {
        "model": self.model,
        "stream": False,
        "format": "json",
        "options": {"num_ctx": 8192, "temperature": 0.1},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": user_prompt,
                "images": [b64_img],
            },
        ],
    }
    try:
      with httpx.Client(timeout=180.0) as client:
        resp = client.post(f"{self.ollama_base_url}/api/chat", json=payload)
    except httpx.ConnectError as exc:
      raise RuntimeError(
          f"Could not connect to Ollama at {self.ollama_base_url}. "
          "Ensure `ollama serve` is running."
      ) from exc
    except httpx.TimeoutException as exc:
      raise RuntimeError(
          f"Ollama request timed out after 180s for model '{self.model}'."
      ) from exc

    if resp.status_code >= 400:
      raise RuntimeError(f"Ollama {resp.status_code}: {resp.text}")

    body = resp.json()
    content = str(body.get("message", {}).get("content", "")).strip()
    if not content:
      err = body.get("error") or f"empty response (done_reason={body.get('done_reason')})"
      raise RuntimeError(f"Ollama returned no content: {err}")
    return _parse_vlm_json(content, clock_time, zone)

  def _call_gemini(
      self,
      frame_bgr: np.ndarray,
      user_prompt: str,
      clock_time: str,
      zone: str,
  ) -> dict[str, Any]:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError

    api_key = os.getenv("GEMINI_API_KEY")
    assert api_key, "GEMINI_API_KEY is not set in environment."

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    success, buf = cv2.imencode(
        ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
    )
    assert success, "Failed to encode frame for Gemini"

    contents = [
        types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"),
        f"{SYSTEM_PROMPT}\n\n{user_prompt}",
    ]
    config = types.GenerateContentConfig(
        temperature=0.1,
        response_mime_type="application/json",
    )

    for attempt in range(3):
      try:
        response = client.models.generate_content(
            model=self.gemini_model,
            contents=contents,
            config=config,
        )
        raw_text = response.text or "{}"
        return _parse_vlm_json(raw_text, clock_time, zone)
      except APIError as exc:
        if exc.code == 429 and attempt < 2:
          time.sleep(15 * (attempt + 1))
          continue
        raise