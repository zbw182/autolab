#!/usr/bin/env python3
"""Piece 3: Master Creative Director & Film Colorist Critiquer.

Compares the ORIGINAL RAW preview against the CURRENT GRADED EDIT across 7 rigorous
professional dimensions, identifies concrete visual flaws by region of the frame,
and outputs targeted `autolab` YAML parameter refinements until the grade reaches
editorial / gallery quality.
"""

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from photo_analyzer import DEFAULT_MODEL, load_api_key
from recipe_synthesizer import clamp_recipe

CRITIQUE_SYSTEM_PROMPT = """You are a world-class Creative Director and Senior Film Colorist (think Magnum Photos, Leica Fotografie International, Wong Kar Wai / Christopher Doyle, Kodak Vision3 print grading).

You are reviewing an automated RAW edit before sign-off. You are given:
- IMAGE 1: The ORIGINAL RAW preview (camera baseline)
- IMAGE 2: The CURRENT GRADED EDIT produced by `autolab`
- The exact `current_recipe` JSON that produced IMAGE 2
- The original `analysis` JSON

BE BRUTALLY HONEST AND SPECIFIC. Do NOT flatter or inflate scores:
- 4.0-5.5 = UNACCEPTABLE: looks almost identical to SOOC (timid/invisible edit), OR looks duller/flatter/muddier/more desaturated than IMAGE 1 (e.g., vibrant blue sky turned gray, misty sea still flat, portrait still washed out)
- 5.6-6.9 = flawed (crushed shadows, blown highlights, muddy casts, overcooked, weak subject pop)
- 7.0-7.9 = decent pro baseline, clearly beats SOOC, but still lacks unmistakable editorial magic
- 8.0-8.6 = strong professional edit, luminous & dimensional, minor polish remaining
- 8.7-9.3 = gallery / editorial magazine ready — unmistakably superior to SOOC, cohesive, luminous, zero obvious flaws
- 9.4-10.0 = extraordinary masterpiece

MANDATORY "KOHKI 10/10" QUALITY GATE:
Your aesthetic target is **Kohki Yamaguchi's signature editorial film look** — bold, unmistakable, luminous, cinematic, NEVER timid or barely-different from SOOC!
- If IMAGE 2 looks barely different from IMAGE 1 (like a timid +5% tweak), you MUST score `editorial_impact <= 5.5` and `pass = false`!
- If skin tones look **sunburned / overly orange-red**, IMMEDIATELY reject (`skin_and_naturalness <= 6.5`): cut `color.hsl.orange.sat_scale` down to `0.86..0.94`, raise `orange.lum_shift` to `+0.06..+0.12`, and lower `local.subject_warmth`!
- If black clothes/shadows are crushed into featureless blobs, raise `tone.shadow_lift` (`+0.30..+0.75`) and ease `tone.contrast`!
- If overcast/sunset skies look flat dead-white, push `local.sky_ev` (`-0.55..-1.05`) + `tone.highlights` (`-0.50..-0.85`) + `tone.dehaze` (`+0.20..+0.45`)!
- ALWAYS preserve `curves` and `calibration` from `current_recipe` (do NOT drop or empty `curves`)!
- Make BOLD, decisive moves in `refined_recipe` using:
- `tone.highlights` (-1.0..0.5) to recover bright skies/clouds/lamps cleanly
- `tone.shadow_lift` (-0.4..1.0) to open crushed valleys/shadows/dark portraits cleanly
- `tone.dehaze` (-0.2..0.8) to cut fog/mist/glass glare and restore crystalline depth
- `local.sky_ev` (-1.4..0.4) & `local.sky_temp` (-0.25..0.25) to independently sculpt bright/overcast skies without darkening cliffs/trees/subjects
- `local.subject_cx/cy/radius` & `local.subject_ev` (0.25..0.75) & `local.subject_warmth` (-0.05..0.08) to put a subtle, natural editorial spotlight on the hero person/subject so they POP cleanly
- `color.saturation` (1.0..1.25), `color.vibrance` (0.08..0.25), `color.color_density` (0.22..0.48), and visible `split_tone` (`shadow_sat` 0.10..0.26, `highlight_sat` 0.10..0.24) so the grade actually has unmistakable Kohki color separation!

Evaluate ALL 7 dimensions (score 1.0-10.0 + 1-sentence specific visual observation referencing actual regions of the image):
1. `tonal_architecture`: Black anchor, shadow weight, midtone separation, highlight rolloff. Flag any milky/gray haze, crushed shadow detail, or blown highlights.
2. `subject_separation`: Does the viewer's eye go IMMEDIATELY to the hero subject? Evaluate figure-ground contrast, luminance hierarchy, and framing/vignette.
3. `color_harmony`: Palette discipline, shadow/highlight split coherence, rich dye density without muddy greens/browns or garish digital oversaturation.
4. `skin_and_naturalness`: If people are present, are skin tones luminous and natural (no green/magenta/orange cast)? If no people, do natural materials feel believable?
5. `atmospheric_integrity`: Does mist/fog/sky/water/wood/foliage feel poetic and tactile (never flat milky gray, never crunchy over-sharpened HDR)?
6. `optical_taste`: Halation, bloom, grain, vignette, and sharpening feel genuinely cinema/film-grade and restrained.
7. `editorial_impact`: Emotional resonance, mood, creative conviction — would a pro publish this in a monograph or portfolio?

Set `"pass": true` ONLY if `overall_score >= 8.7` AND every single dimension is `>= 8.0`.

When `"pass": false` (or when polish can meaningfully elevate the frame), output a `refined_recipe` JSON (same exact schema as `current_recipe`) with **disciplined, targeted parameter adjustments** that fix the exact flaws you identified while preserving `what_works`. Do NOT make wild random swings — think like a colorist making precise 0.02–0.15 moves on a DaVinci Resolve panel.

Return ONLY a valid JSON object matching this exact schema:
{
  "scores": {
    "tonal_architecture": {"score": 8.0, "note": "string"},
    "subject_separation": {"score": 8.0, "note": "string"},
    "color_harmony": {"score": 8.0, "note": "string"},
    "skin_and_naturalness": {"score": 8.0, "note": "string"},
    "atmospheric_integrity": {"score": 8.0, "note": "string"},
    "optical_taste": {"score": 8.0, "note": "string"},
    "editorial_impact": {"score": 8.0, "note": "string"}
  },
  "overall_score": 8.0,
  "pass": false,
  "what_works": ["string", "..."],
  "critical_flaws": ["string referencing specific regions/colors/tones", "..."],
  "refinement_plan": "1-2 sentence summary of the exact moves made in refined_recipe",
  "refined_recipe": { ... complete autolab recipe JSON ... }
}"""


def critique_edit(
    orig_png_bytes: bytes,
    edit_jpg_bytes: bytes,
    current_recipe: dict[str, Any],
    base_look: dict[str, Any],
    analysis: dict[str, Any],
    iteration: int,
    history_notes: list[str],
    best_jpg_bytes: bytes | None = None,
    best_score: float | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    api_key = load_api_key()
    b64_orig = base64.b64encode(orig_png_bytes).decode("ascii")
    b64_edit = base64.b64encode(edit_jpg_bytes).decode("ascii")

    prior_ctx = ""
    if history_notes:
        prior_ctx = "PRIOR ITERATION HISTORY:\n" + "\n".join(f"- {n}" for n in history_notes) + "\n\n"
    if best_score is not None:
        prior_ctx += (
            f"BEST SO FAR: score={best_score:.2f}/10 (shown as IMAGE 3 if provided). "
            "Compare CURRENT EDIT against both ORIGINAL and BEST SO FAR so you never spiral into flatter/worse moves.\n\n"
        )

    text_prompt = (
        f"ITERATION: {iteration}\n"
        f"{prior_ctx}"
        f"CURRENT RECIPE JSON:\n{json.dumps(current_recipe, indent=2)}\n\n"
        f"ORIGINAL ANALYSIS SUMMARY:\n"
        f"{json.dumps({k: analysis.get(k) for k in ('scene_context', 'raw_diagnosis', 'creative_direction')}, indent=2)}\n\n"
        "Compare IMAGE 1 (original RAW) and IMAGE 2 (current edit) with extreme rigor. "
        "Critique BOTH tonal foundation AND creative color story (split-tone, HSL separation, atmosphere, optical taste). "
        "Return your structured critique and refined_recipe JSON."
    )

    gen_config: dict[str, Any] = {
        "temperature": 0.2,
        "responseMimeType": "application/json",
    }
    if model.startswith(("gemini-3", "gemini-4")):
        # Use genuine reasoning depth for pro-level visual critique
        gen_config["thinkingConfig"] = {"thinkingLevel": "MEDIUM"}

    user_parts: list[dict[str, Any]] = [
        {"text": "IMAGE 1 — ORIGINAL RAW PREVIEW:"},
        {"inlineData": {"mimeType": "image/png", "data": b64_orig}},
        {"text": "IMAGE 2 — CURRENT GRADED EDIT:"},
        {"inlineData": {"mimeType": "image/jpeg", "data": b64_edit}},
    ]
    if best_jpg_bytes is not None:
        user_parts.extend([
            {"text": "IMAGE 3 — BEST EDIT SO FAR:"},
            {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(best_jpg_bytes).decode("ascii")}},
        ])
    user_parts.append({"text": text_prompt})

    payload = {
        "systemInstruction": {"parts": [{"text": CRITIQUE_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": gen_config,
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Gemini critique HTTP {e.code}: {body}") from None

    parts = ((data["candidates"][0].get("content") or {}).get("parts")) or []
    raw = "".join(p.get("text", "") for p in parts).strip()
    result = json.loads(raw)

    # Enforce strict pass rule & clamp refined recipe
    scores = result.get("scores") or {}
    dim_vals = [float(v.get("score", 0)) for v in scores.values() if isinstance(v, dict)]
    if dim_vals:
        computed_avg = round(sum(dim_vals) / len(dim_vals), 2)
        result["overall_score"] = computed_avg
        result["pass"] = computed_avg >= 8.7 and min(dim_vals) >= 8.0

    if isinstance(result.get("refined_recipe"), dict):
        result["refined_recipe"] = clamp_recipe(result["refined_recipe"], base_look)
    else:
        result["refined_recipe"] = current_recipe

    return result
