from __future__ import annotations

import hashlib
from typing import Any
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)


def _embed_text(text: str, dim: int = 128) -> list[float]:
  """Deterministic lightweight local embedding using hashed n-gram buckets.

  Avoids heavy model downloads on first run while enabling dense similarity
  search across captions, zones, and objects.
  """
  vec = [0.0] * dim
  tokens = text.lower().split()
  if not tokens:
    return vec

  for i, tok in enumerate(tokens):
    h = hashlib.md5(tok.encode("utf-8")).digest()
    idx = int.from_bytes(h[:4], "little") % dim
    sign = 1.0 if (h[4] % 2 == 0) else -1.0
    vec[idx] += sign

    if i + 1 < len(tokens):
      bigram = f"{tok}_{tokens[i + 1]}"
      hb = hashlib.md5(bigram.encode("utf-8")).digest()
      b_idx = int.from_bytes(hb[:4], "little") % dim
      b_sign = 1.0 if (hb[4] % 2 == 0) else -1.0
      vec[b_idx] += 0.5 * b_sign

  norm = sum(x * x for x in vec) ** 0.5
  if norm > 0:
    vec = [x / norm for x in vec]
  return vec


class FrameIndexStore:
  """Qdrant-backed frame-by-frame store supporting semantic & metadata queries."""

  def __init__(
      self,
      collection_name: str = "drone_frames",
      vector_dim: int = 128,
      path: str | None = None,
  ) -> None:
    self.collection_name = collection_name
    self.vector_dim = vector_dim
    # Use local disk path if provided, else in-memory for zero-friction runs
    self.client = QdrantClient(path=path) if path else QdrantClient(":memory:")
    self._ensure_collection()

  def _ensure_collection(self) -> None:
    existing = [c.name for c in self.client.get_collections().collections]
    if self.collection_name not in existing:
      self.client.create_collection(
          collection_name=self.collection_name,
          vectors_config=VectorParams(
              size=self.vector_dim, distance=Distance.COSINE
          ),
      )

  def index_events(self, events: list[dict[str, Any]]) -> int:
    """Index analyzed frame events into Qdrant with structured metadata."""
    points: list[PointStruct] = []
    for ev in events:
      caption = str(ev.get("caption", ""))
      objects = [str(o) for o in (ev.get("objects") or [])]
      zone = str(ev.get("zone", "Main Gate"))
      clock_time = str(ev.get("clock_time", "00:01:00"))
      sec = int(ev.get("timestamp_sec", 0))
      has_alert = bool(ev.get("has_alert", False))

      searchable_text = f"{caption} | objects: {', '.join(objects)} | zone: {zone} | time: {clock_time}"
      vector = _embed_text(searchable_text, dim=self.vector_dim)

      point_id = str(
          uuid.uuid5(
              uuid.NAMESPACE_DNS,
              f"{self.collection_name}:{sec}:{ev.get('frame_id', sec)}",
          )
      )
      points.append(
          PointStruct(
              id=point_id,
              vector=vector,
              payload={
                  "timestamp_sec": sec,
                  "clock_time": clock_time,
                  "zone": zone,
                  "objects": objects,
                  "objects_text": " ".join(objects).lower(),
                  "caption": caption,
                  "has_alert": has_alert,
              },
          )
      )

    if points:
      self.client.upsert(collection_name=self.collection_name, points=points)
    return len(points)

  def query(
      self,
      question: str,
      zone: str | None = None,
      object_keyword: str | None = None,
      top_k: int = 5,
  ) -> list[dict[str, Any]]:
    """Retrieve matching frames using semantic similarity + optional zone filter."""
    must_conditions = []
    if zone:
      must_conditions.append(
          FieldCondition(key="zone", match=MatchValue(value=zone))
      )
    query_filter = Filter(must=must_conditions) if must_conditions else None

    q_vec = _embed_text(question, dim=self.vector_dim)
    hits = self.client.query_points(
        collection_name=self.collection_name,
        query=q_vec,
        query_filter=query_filter,
        limit=top_k * 2 if object_keyword else top_k,
        with_payload=True,
    ).points

    results: list[dict[str, Any]] = []
    kw = object_keyword.strip().lower() if object_keyword else None
    for h in hits:
      payload = dict(h.payload or {})
      if kw:
        haystack = f"{payload.get('objects_text', '')} {payload.get('caption', '').lower()}"
        if kw not in haystack:
          continue
      payload["score"] = round(float(h.score or 0.0), 4)
      results.append(payload)
      if len(results) >= top_k:
        break

    return results