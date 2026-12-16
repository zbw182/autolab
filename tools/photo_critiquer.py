#!/usr/bin/env python3
"""Piece 3: Master Creative Director & Film Colorist Critiquer.

Compares the ORIGINAL RAW preview against the CURRENT GRADED EDIT across 7 rigorous
professional dimensions, identifies concrete visual flaws by region of the frame,
and outputs targeted `autolab` YAML parameter refinements until the grade reaches
editorial / gallery quality.
"""

import base64
import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from hero_bank import load_taste_rules
from photo_analyzer import DEFAULT_MODEL, load_api_key
from recipe_synthesizer import clamp_recipe


def compute_edit_scopes(edit_jpg_bytes: bytes, recipe: dict[str, Any]) -> dict[str, Any]:
    """Compute objective pixel scopes on the rendered edit (p02..p98, flatness, clipping, subject luma)."""
    im = Image.open(io.BytesIO(edit_jpg_bytes)).convert("RGB")
    im.thumbnail((640, 640), Image.Resampling.BILINEAR)
    gray = im.convert("L")
    hist = gray.histogram()
    tot = sum(hist) or 1

    def pct(q: float) -> float:
        acc = 0
        for i, c in enumerate(hist):
            acc += c
            if acc >= tot * q:
                return round(i / 255.0, 3)
        return 1.0

    p02, p10, p50, p90, p98 = pct(0.02), pct(0.10), pct(0.50), pct(0.90), pct(0.98)
    pct_crushed = round(sum(hist[:8]) / tot * 100.0, 2)
    pct_clipped = round(sum(hist[248:]) / tot * 100.0, 2)
    hsv = im.convert("HSV")
    mean_sat = round(ImageStat.Stat(hsv).mean[1] / 255.0, 3)

    # Subject-mask box luma (if local subject spotlight is configured)
    loc = recipe.get("local") or {}
    cx = float(loc.get("subject_cx", 0.5))
    cy = float(loc.get("subject_cy", 0.52))
    rad = float(loc.get("subject_radius", 0.25))
    w, h = gray.size
    x0 = max(0, int((cx - rad * 0.6) * w))
    y0 = max(0, int((cy - rad * 0.6) * h))
    x1 = min(w, max(x0 + 8, int((cx + rad * 0.6) * w)))
    y1 = min(h, max(y0 + 8, int((cy + rad * 0.6) * h)))
    subj_luma = round(ImageStat.Stat(gray.crop((x0, y0, x1, y1))).mean[0] / 255.0, 3)

    flags: list[str] = []
    if p02 > 0.11:
        flags.append(f"FLAT_MILKY_SHADOWS (p02={p02} > 0.11 — gently anchor black_point without crushing foliage/clothes)")
    if (p90 - p10) < 0.36:
        flags.append(f"LOW_CONTRAST_SPREAD (p90-p10={round(p90-p10, 3)})")
    if pct_crushed > 10.0:
        flags.append(f"CRUSHED_BLACKS ({pct_crushed}% < 3% — raise shadow_lift & cut black_point/contrast!)")
    if pct_clipped > 10.0:
        flags.append(f"CLIPPED_HIGHLIGHTS ({pct_clipped}% > 97%)")
    if subj_luma > 0.62 and pct_clipped > 3.0:
        flags.append(f"OVEREXPOSED_SUBJECT (subject_region_mean_luma={subj_luma} & clipped={pct_clipped}% — ease ev_bias/highlights)")
    if p50 > 0.56:
        flags.append(f"OVEREXPOSED_MIDTONES (p50={p50} > 0.56 — ease auto_exposure.ev_bias)")

    return {
        "luma_percentiles": {"p02": p02, "p10": p10, "p50": p50, "p90": p90, "p98": p98},
        "spread_p90_p10": round(p90 - p10, 3),
        "shadow_toe_gap_p10_p02": round(p10 - p02, 3),
        "pct_crushed_blacks": pct_crushed,
        "pct_clipped_highlights": pct_clipped,
        "mean_saturation": mean_sat,
        "subject_region_mean_luma": subj_luma,
        "scope_flags": flags,
    }


def apply_recipe_patches(base_recipe: dict[str, Any], patches: dict[str, Any]) -> dict[str, Any]:
    """Apply sparse dot-path parameter patches onto a recipe without drifting untouched fields/curves."""
    out = json.loads(json.dumps(base_recipe))
    for path, val in patches.items():
        if not isinstance(path, str) or path.startswith("curves") or path.startswith("calibration"):
            continue
        parts = path.split(".")
        cur = out
        for key in parts[:-1]:
            if key not in cur or not isinstance(cur[key], dict):
                cur[key] = {}
            cur = cur[key]
        cur[parts[-1]] = val
    return out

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

When `"pass": false` (or when polish can meaningfully elevate the frame), output **SPARSE `recipe_patches`** — a flat JSON map of ONLY the exact dot-path parameters you want to change (e.g. `{"tone.black_point": 0.022, "tone.shadow_lift": 0.12, "tone.contrast": 1.24, "tone.dehaze": 0.35, "local.subject_cy": 0.46}`)!
- **Why sparse patches:** Everything you do NOT list stays 100% locked to the best recipe so far (preserving Kohki RGB curves, calibration, and every parameter that already works!).
- **LANDSCAPE & NATURAL TRAVEL COLOR CRAFT GATE (CRITICAL for mountains/lakes/forests/nature):**
  - Compare IMAGE 2 directly against IMAGE 1 (SOOC)! Your goal is a **luminous, airy, natural National Geographic / Provia / Portra landscape** that clearly improves on SOOC — NEVER a dark, crunchy, moody street-noir edit!
  - Immediately reject (`tonal_architecture <= 6.2` or `color_harmony <= 6.2`, `pass = false`) if IMAGE 2:
    - Crushes evergreen pine forests, valley floors, or foreground rocks into `#000000` ink-black voids OR muddy lifted matte gray
    - Mutates glacial turquoise/emerald water into dark murky steel-blue or chalky cyan
    - Pollutes white snow, glaciers, or clouds with a cyan/blue highlight or sky tint (`highlight_hue: 200..230` or strong negative `sky_temp`)
    - Applies a dark top-edge `sky_ev` gradient on a frame with **NO visible sky** (darkening upper trees/cliffs!), OR over-darkens a daylight sky into fake electric polarized blue (`sky_ev < -0.35`)
    - Looks crunchy/over-sharpened/HDR (`micro_contrast > 0.12` or harsh shadows on gravel/boulders)
- **BACKLIT GOLDEN-HOUR & CLEAN SKIN GATE (CRITICAL):**
  - Compare the subject's face luminance and shadow detail in IMAGE 2 vs IMAGE 1 (SOOC): if IMAGE 2 **darkened a luminous face into muddy brown/reddish-brown** OR **crushed dark hoodies, trousers, or green foliage into pitch-black voids**, you MUST IMMEDIATELY reject (`tonal_architecture <= 6.2`, `skin_and_naturalness <= 6.2`, `pass = false`)!
  - Fix by raising `tone.shadow_lift` (`+0.25..+0.55`), easing `tone.contrast` (`1.00..1.14`), lowering `tone.black_point` (`0.0..0.008`), keeping airy golden-hour glow intact, and using a gentle `local.subject_ev` (`+0.15..+0.32`) if the subject is backlit!
- Check `RENDERED_EDIT_SCOPES` carefully:
  - If `scope_flags` flags `CRUSHED_BLACKS`, lift shadows and ease contrast/black_point immediately!
  - If `scope_flags` flags `OVEREXPOSED_SUBJECT` or `OVEREXPOSED_MIDTONES`, ease `auto_exposure.ev_bias` and apply `tone.highlights` (`-0.30..-0.65`) without crushing shadows.
  - NEVER reward harsh global contrast/saturation over clean luminous skin and natural shadow roll-off!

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
  "refinement_plan": "1-2 sentence summary of the exact moves made in recipe_patches",
  "recipe_patches": {
    "tone.black_point": 0.022,
    "tone.contrast": 1.22
  }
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
    best_recipe: dict[str, Any] | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    api_key = load_api_key()
    b64_orig = base64.b64encode(orig_png_bytes).decode("ascii")
    b64_edit = base64.b64encode(edit_jpg_bytes).decode("ascii")
    scopes = compute_edit_scopes(edit_jpg_bytes, current_recipe)
    taste_rules = load_taste_rules()

    prior_ctx = ""
    if taste_rules:
        prior_ctx += f"PHOTOGRAPHER TASTE RULES (MANDATORY):\n{taste_rules}\n\n"
    if history_notes:
        prior_ctx += "PRIOR ITERATION HISTORY:\n" + "\n".join(f"- {n}" for n in history_notes) + "\n\n"
    if best_score is not None:
        prior_ctx += (
            f"BEST SO FAR: score={best_score:.2f}/10 (shown as IMAGE 3 if provided). "
            "If CURRENT EDIT regressed below BEST SO FAR, your `recipe_patches` will be applied cleanly onto BEST SO FAR.\n\n"
        )

    # Compact recipe view (omit verbose curve point arrays from prompt; curves stay locked)
    compact_recipe = {k: v for k, v in current_recipe.items() if k != "curves"}
    text_prompt = (
        f"ITERATION: {iteration}\n"
        f"{prior_ctx}"
        f"RENDERED_EDIT_SCOPES (ACTUAL PIXEL TELEMETRY OF IMAGE 2):\n{json.dumps(scopes, indent=2)}\n\n"
        f"CURRENT RECIPE JSON (curves locked intact):\n{json.dumps(compact_recipe, indent=2)}\n\n"
        f"ORIGINAL ANALYSIS SUMMARY:\n"
        f"{json.dumps({k: analysis.get(k) for k in ('scene_context', 'raw_diagnosis', 'creative_direction')}, indent=2)}\n\n"
        "Compare IMAGE 1 (original RAW) and IMAGE 2 (current edit) using both your eyes AND RENDERED_EDIT_SCOPES. "
        "Return your structured critique and sparse `recipe_patches` JSON."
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

    result["scopes"] = scopes
    # Choose anchor recipe: if current iter regressed below best_score, roll back and patch best_recipe!
    cur_score = float(result.get("overall_score", 0.0))
    anchor_recipe = (
        best_recipe
        if (best_recipe is not None and best_score is not None and cur_score < best_score)
        else current_recipe
    )

    if isinstance(result.get("recipe_patches"), dict) and result["recipe_patches"]:
        patched = apply_recipe_patches(anchor_recipe, result["recipe_patches"])
        result["refined_recipe"] = clamp_recipe(patched, base_look)
    elif isinstance(result.get("refined_recipe"), dict):
        result["refined_recipe"] = clamp_recipe(result["refined_recipe"], base_look)
    else:
        result["refined_recipe"] = anchor_recipe

    return result
