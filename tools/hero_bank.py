#!/usr/bin/env python3
"""Hero Recipe Bank (RAG) for AutoLab v4.

Retrieves the closest Daniel-approved hero recipes & taste rules for any new photo
based on genre, lighting, and mood overlap.
"""

import json
import re
from pathlib import Path
from typing import Any

BANK_DIR = Path("/root/Projects/autolab/hero_bank")
INDEX_PATH = BANK_DIR / "index.json"
RULES_PATH = BANK_DIR / "taste_rules.md"


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower())) - {
        "the", "and", "with", "from", "into", "that", "this", "for", "through", "over", "down"
    }


def load_taste_rules() -> str:
    if RULES_PATH.exists():
        return RULES_PATH.read_text(encoding="utf-8").strip()
    return ""


def retrieve_hero_references(analysis: dict[str, Any], top_k: int = 2) -> list[dict[str, Any]]:
    """Return top_k closest approved hero recipes (with compact YAML) for the given analysis."""
    if not INDEX_PATH.exists():
        return []
    try:
        entries = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []

    sc = analysis.get("scene_context") or {}
    q_genre = (sc.get("genre") or "").lower()
    q_light = _tokens(sc.get("lighting") or "")
    q_mood = _tokens(sc.get("mood") or "")

    scored: list[tuple[float, dict[str, Any]]] = []
    for e in entries:
        score = 0.0
        eg = (e.get("genre") or "").lower()
        if eg and eg == q_genre:
            score += 3.0
        elif eg and q_genre and (eg.split("_")[0] == q_genre.split("_")[0]):
            score += 1.5
        e_light = _tokens(e.get("lighting") or "")
        e_mood = _tokens(e.get("mood") or "")
        score += 1.2 * len(q_light & e_light)
        score += 0.6 * len(q_mood & e_mood)
        if e.get("score"):
            score += 0.05 * float(e["score"])
        scored.append((score, e))

    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[dict[str, Any]] = []
    for _, e in scored[:top_k]:
        rec_path = BANK_DIR / e["recipe_path"]
        yaml_text = rec_path.read_text(encoding="utf-8") if rec_path.exists() else ""
        # Strip long curves arrays from prompt excerpt (curves come from base_look intact)
        compact_lines = [l for l in yaml_text.splitlines() if not l.strip().startswith(("master:", "red:", "green:", "blue:"))]
        out.append({
            "id": e["id"],
            "genre": e.get("genre"),
            "lighting": e.get("lighting"),
            "base_look": e.get("base_look"),
            "score": e.get("score"),
            "recipe_excerpt": "\n".join(compact_lines[:55]),
        })
    return out
