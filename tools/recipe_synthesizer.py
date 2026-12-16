#!/usr/bin/env python3
"""Piece 2: Recipe Synthesizer — converts a Photo Analysis JSON into a tailored autolab YAML look."""

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from hero_bank import load_taste_rules, retrieve_hero_references
from photo_analyzer import DEFAULT_MODEL, load_api_key

LOOKS_DIR = Path("/root/Projects/autolab/looks")

SYNTH_SYSTEM_PROMPT = """You are a senior film colorist translating a Photo Analysis & Edit Plan into a precise `autolab` YAML grading recipe (returned as JSON matching the exact `autolab` LookConfig schema).

You will be given:
1. The structured `analysis` JSON (scene_context, raw_diagnosis, basic_adjustments, creative_direction).
2. The starting `base_look` parameter dictionary from `autolab/looks/<name>.yaml`.

Your job is to synthesize a bespoke, cohesive, gallery-grade look for THIS specific photograph by combining:
- The technical corrections from `basic_adjustments` (anchored blacks, proper EV bias, contrast, micro-contrast, WB)
- The creative color story, 6-channel HSL tuning, split-toning, and optics (halation, bloom, grain, vignette, sharpening) from `creative_direction`

STRICT PARAMETER BOUNDS (never exceed):
- auto_exposure.ev_bias: -1.5..1.5
- auto_exposure.target_key: 0.10..0.24
- auto_exposure.highlight_protect: 0.70..0.98
- white_balance.auto_correct_strength: 0.0..0.50
- white_balance.temp_shift: -0.20..0.20
- white_balance.tint_shift: -0.15..0.15
- tone.contrast: 0.90..1.42
- tone.shadow_lift: -0.40..1.00 (REAL Lightroom-grade shadow recovery: +0.45 to +0.85 lifts dark valleys/faces cleanly; -0.10 to -0.25 deepens moody shadows)
- tone.highlights: -1.00..0.50 (REAL Lightroom-grade highlight recovery: -0.45 to -0.85 recovers bright clouds/skies/lamps cleanly without dulling midtones!)
- tone.dehaze: -0.20..0.80 (atmospheric dehaze: +0.20 to +0.55 cuts mist/window glare & restores deep crystalline contrast and color!)
- tone.highlight_rolloff: 0.20..0.75
- tone.black_point: 0.0..0.04
- tone.matte_lift: 0.0..0.03
- tone.micro_contrast: 0.0..0.28

CRITICAL CREATIVE BOLDNESS & KOHKI DNA RULE:
Your PRIMARY aesthetic anchor is **Kohki Yamaguchi's Signature Preset Pack** (`kohki`, `ks_classic_2`, `ks_classic_3`, `ks_mod_1`, `ks_mod_2`, `balmy`, `balmy_2`, `brisker`, `brisker_2`):
- **ALWAYS preserve `base_look.curves` and `base_look.calibration` intact!** Those RGB S-curves and primary calibrations ARE the unmistakable Kohki film look — do NOT flatten or delete them!
- **Make the edit BOLD and UNMISTAKABLE**, never timid or SOOC-like:
  - **Sunny / Golden-Hour / Backlit Portraits (`golden_hour` Flow — CRITICAL!):**
    - EMPHASIZE THE GOLDEN HOUR GLOW! Set `white_balance.auto_correct_strength = 0.0` (NEVER let auto-WB neutralize warm sunset sunlight!), push warm `white_balance.temp_shift` (`+0.06..+0.14`) and gentle rosy `tint_shift` (`+0.01..+0.03`).
    - Keep `split_tone` WARM (`highlight_hue: 36..44, highlight_sat: 0.12..0.20`, `shadow_hue: 25..38, shadow_sat: 0.04..0.09` — NEVER cold blue `220` in golden-hour shadows!).
    - Keep `tone.shadow_lift` open (`+0.20..+0.42`), `tone.contrast` soft (`1.00..1.08`), `tone.black_point <= 0.005`, `tone.highlights` gentle (`-0.08..-0.25` — let the golden sun and rim light glow with `bloom_strength: 0.06..0.12` + `halation_strength: 0.08..0.14`!), and `local.sky_ev` near `0.0` (or warm `sky_temp: +0.06..+0.12` — NEVER darken golden skies!).
  - **Shaded / Overcast Portraits (Kohki Portrait Flow):** Creamy, luminous, non-sunburned skin — keep `color.hsl.orange.sat_scale` in `0.86..0.98` and `orange.lum_shift` in `+0.04..+0.12`. **CRITICAL ANTI-OVEREXPOSURE RULE:** NEVER stack `auto_exposure.ev_bias > +0.20` WITH high `shadow_lift` AND high `local.subject_ev` on well-lit daylight portraits! Keep `local.subject_ev` in `0.0..0.28` (only push `>0.20` on genuinely dark backlit faces), keep `auto_exposure.ev_bias` in `-0.25..+0.20` on daylight portraits, and use `tone.highlights` (`-0.35..-0.75`) + `local.sky_ev` (`-0.45..-0.95`) so skies and highlights never blow out.
  - **Nature / Alpine / Lake / Mountain Landscapes (`landscape_natural` Flow — CRITICAL!):**
    - NEVER crush evergreen pine forests, valley floors, or foreground rocks to ink black! Keep `tone.shadow_lift` open (`+0.18..+0.48`), `tone.black_point` very low (`0.0..0.008`), `tone.matte_lift = 0.0`, `tone.contrast` restrained (`1.00..1.12`), and `tone.micro_contrast` gentle (`0.04..0.10`, NEVER crunchy HDR!).
    - NEVER mutate iconic natural colors: keep `color.hsl.green.sat_scale` in `0.95..1.12` (lush natural evergreens, NEVER `0.60`!), keep `cyan/blue` luminous & true for glacial turquoise lakes, and keep `split_tone.highlight_sat <= 0.05` (and ONLY warm `35..50`, NEVER cyan `210..225` which pollutes white snow & glaciers!).
    - **STRICT `sky_ev` GATE:** If `scene_context.has_visible_sky` is `false` (e.g., telephoto of a boathouse/forest/water with no sky!), you MUST set `local.sky_ev = 0.0` and `local.sky_temp = 0.0`! Even when sky IS visible, keep `local.sky_ev` gentle (`-0.08..-0.28`) and `tone.highlights` restrained (`-0.15..-0.40`) so skies stay bright, airy, and natural — never dark polarized mud!
  - **Urban Street / Architecture (Kohki Street Flow):** Strong atmospheric depth using Kohki's signature muted emerald greens, cool split-tone, and creamy film fade!
  - **Mixed indoor / tungsten / night scenes:** Aggressively neutralize ugly yellow/green casts via `white_balance.temp_shift` (`-0.08..-0.18`) and `auto_correct_strength` (`0.30..0.48`), lift dark faces cleanly with `shadow_lift` + `local.subject_ev`, and preserve deep clean blacks!
- split_tone.shadow_hue / midtone_hue / highlight_hue: 0..360
- split_tone.shadow_sat / highlight_sat: 0.0..0.35
- split_tone.midtone_sat: 0.0..0.12
- split_tone.balance: -0.3..0.3
- color.saturation: 0.75..1.30
- color.vibrance: -0.10..0.30
- color.color_density: 0.0..0.55
- color.skin_protect: 0.0..0.95
- color.hsl.<band>.hue_shift: -25..25, sat_scale: 0.65..1.40, lum_shift: -0.15..0.15
- optics.halation_strength: 0.0..0.40, halation_threshold: 0.55..0.90, halation_radius: 8..28
- optics.bloom_strength: 0.0..0.20, bloom_radius: 14..40
- optics.grain_amount: 0.0..0.05, grain_size: 0.8..2.0
- optics.vignette_strength: 0.0..0.45
- optics.output_sharpen: 0.0..0.25
- local.sky_ev: -1.4..0.4 (luminance-aware top sky gradient EV: use -0.45 to -0.95 on bright overcast/sunny skies to sculpt clouds & sky drama without darkening cliffs/trees/heads!)
- local.sky_temp: -0.25..0.25 (negative = cool slate/cerulean sky, positive = warm golden sky)
- local.sky_end_y: 0.20..0.60 (vertical extent of sky gradient from top, e.g. 0.40)
- local.subject_cx / subject_cy: 0.15..0.85 (normalized X,Y center of the hero subject — e.g. 0.52, 0.55 for a centered portrait!)
- local.subject_radius: 0.15..0.55 (Gaussian spotlight radius around hero subject)
- local.subject_ev: -0.3..0.95 (radial subject dodge: use +0.30 to +0.65 on backlit/overcast portraits to make the person POP luminously!)
- local.subject_warmth: -0.15..0.20 (subtle warm glow on subject skin/face, e.g. +0.06)

Output ONLY a valid JSON object matching the exact `base_look` schema (keys: name, description, auto_exposure, white_balance, tone, split_tone, color, optics, local)."""


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse autolab's look YAML files including nested curve point lists (`- - x\\n  - y`)."""
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text)
    except ImportError:
        pass
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        i += 1
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val == ">":
            folded = []
            while i < len(lines):
                nxt = lines[i]
                if nxt.strip() and (len(nxt) - len(nxt.lstrip(" "))) <= indent:
                    break
                folded.append(nxt.strip())
                i += 1
            stack[-1][1][key] = " ".join(s for s in folded if s)
        elif val == "[]":
            stack[-1][1][key] = []
        elif val.startswith("[") and val.endswith("]"):
            try:
                stack[-1][1][key] = json.loads(val)
            except Exception:
                stack[-1][1][key] = []
        elif val == "":
            # Peek ahead: is this a YAML list of [x, y] pairs (like curves.master/red/green/blue)?
            if i < len(lines) and lines[i].lstrip(" ").startswith("- - "):
                pts: list[list[float]] = []
                while i < len(lines):
                    l1 = lines[i]
                    s1 = l1.strip()
                    if not s1:
                        i += 1
                        continue
                    if not s1.startswith("- - "):
                        break
                    x_val = float(s1[4:].strip())
                    i += 1
                    if i < len(lines):
                        s2 = lines[i].strip()
                        if s2.startswith("- "):
                            y_val = float(s2[2:].strip())
                            pts.append([x_val, y_val])
                            i += 1
                stack[-1][1][key] = pts
            else:
                new_dict: dict[str, Any] = {}
                stack[-1][1][key] = new_dict
                stack.append((indent, new_dict))
        else:
            stack[-1][1][key] = _parse_scalar(val)
    return root


def _parse_scalar(val: str) -> Any:
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    try:
        if "." not in val and "e" not in low:
            return int(val)
        return float(val)
    except ValueError:
        return val


def dump_yaml(data: dict[str, Any], indent: int = 0) -> str:
    """Serialize a clean nested dict to valid YAML (zero external deps)."""
    lines: list[str] = []
    pad = " " * indent
    for k, v in data.items():
        if isinstance(v, dict):
            if not v:
                continue
            lines.append(f"{pad}{k}:")
            lines.append(dump_yaml(v, indent + 2))
        elif isinstance(v, list):
            if not v:
                continue
            lines.append(f"{pad}{k}: {json.dumps(v)}")
        elif isinstance(v, bool):
            lines.append(f"{pad}{k}: {'true' if v else 'false'}")
        elif isinstance(v, (int, float)):
            lines.append(f"{pad}{k}: {round(v, 4) if isinstance(v, float) else v}")
        elif isinstance(v, str):
            safe = v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
            lines.append(f'{pad}{k}: "{safe}"')
    return "\n".join(lines)


def load_base_look(look_name: str) -> dict[str, Any]:
    path = LOOKS_DIR / f"{look_name}.yaml"
    if not path.exists():
        path = LOOKS_DIR / "neutral_film.yaml"
    return parse_simple_yaml(path.read_text(encoding="utf-8"))


def clamp_recipe(recipe: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge onto base defaults and enforce safe numeric bounds."""
    merged = json.loads(json.dumps(base))

    def _merge(dst: dict, src: dict, parent_key: str = "") -> None:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                _merge(dst[k], v, k)
            elif (
                k in dst
                or k in ("name", "description", "local")
                or (parent_key == "tone" and k in ("highlights", "dehaze"))
            ):
                dst[k] = v

    _merge(merged, recipe)

    def _cl(d: dict, k: str, lo: float, hi: float) -> None:
        if isinstance(d.get(k), (int, float)):
            d[k] = round(max(lo, min(hi, float(d[k]))), 4)

    ae = merged.get("auto_exposure", {})
    _cl(ae, "ev_bias", -1.5, 1.5)
    _cl(ae, "target_key", 0.08, 0.25)
    _cl(ae, "highlight_protect", 0.65, 0.98)

    wb = merged.get("white_balance", {})
    _cl(wb, "auto_correct_strength", 0.0, 0.5)
    _cl(wb, "temp_shift", -0.22, 0.22)
    _cl(wb, "tint_shift", -0.16, 0.16)

    tn = merged.get("tone", {})
    _cl(tn, "contrast", 0.88, 1.45)
    _cl(tn, "shadow_lift", -0.40, 1.00)
    _cl(tn, "highlights", -1.00, 0.50)
    _cl(tn, "dehaze", -0.25, 0.85)
    _cl(tn, "highlight_rolloff", 0.15, 0.78)
    _cl(tn, "black_point", 0.0, 0.045)
    _cl(tn, "matte_lift", 0.0, 0.035)
    _cl(tn, "micro_contrast", 0.0, 0.30)

    st = merged.get("split_tone", {})
    _cl(st, "shadow_sat", 0.0, 0.36)
    _cl(st, "midtone_sat", 0.0, 0.14)
    _cl(st, "highlight_sat", 0.0, 0.36)
    _cl(st, "balance", -0.35, 0.35)

    co = merged.get("color", {})
    _cl(co, "saturation", 0.70, 1.35)
    _cl(co, "vibrance", -0.15, 0.32)
    _cl(co, "color_density", 0.0, 0.55)
    _cl(co, "skin_protect", 0.0, 0.95)
    for band in (co.get("hsl") or {}).values():
        if isinstance(band, dict):
            _cl(band, "hue_shift", -25.0, 25.0)
            _cl(band, "sat_scale", 0.60, 1.45)
            _cl(band, "lum_shift", -0.18, 0.18)

    op = merged.get("optics", {})
    _cl(op, "halation_strength", 0.0, 0.42)
    _cl(op, "halation_threshold", 0.50, 0.92)
    _cl(op, "halation_radius", 6.0, 30.0)
    _cl(op, "bloom_strength", 0.0, 0.22)
    _cl(op, "bloom_radius", 10.0, 42.0)
    _cl(op, "grain_amount", 0.0, 0.055)
    _cl(op, "grain_size", 0.8, 2.2)
    _cl(op, "vignette_strength", 0.0, 0.48)
    _cl(op, "output_sharpen", 0.0, 0.28)

    if isinstance(recipe.get("local"), dict):
        loc = dict(recipe["local"])
        _cl(loc, "sky_ev", -1.4, 0.5)
        _cl(loc, "sky_temp", -0.3, 0.3)
        _cl(loc, "sky_end_y", 0.15, 0.70)
        _cl(loc, "subject_cx", 0.10, 0.90)
        _cl(loc, "subject_cy", 0.10, 0.90)
        _cl(loc, "subject_radius", 0.12, 0.60)
        _cl(loc, "subject_ev", -0.4, 0.45)
        _cl(loc, "subject_warmth", -0.2, 0.25)
        merged["local"] = loc

    # Always preserve authentic Kohki RGB tone curves & calibration unless explicitly refined with valid points
    if isinstance(base.get("curves"), dict):
        merged_curves = merged.get("curves")
        if not isinstance(merged_curves, dict) or not any(merged_curves.values()):
            merged["curves"] = json.loads(json.dumps(base["curves"]))

    return merged


def synthesize_recipe(
    analysis: dict[str, Any],
    style_override: str | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    api_key = load_api_key()
    base_name = style_override or (
        (analysis.get("creative_direction") or {}).get("recommended_base_look") or "neutral_film"
    )
    base_look = load_base_look(base_name)
    hero_refs = retrieve_hero_references(analysis, top_k=2)
    taste_rules = load_taste_rules()

    rag_ctx = ""
    if taste_rules:
        rag_ctx += f"PHOTOGRAPHER TASTE RULES (MANDATORY):\n{taste_rules}\n\n"
    if hero_refs:
        rag_ctx += "CLOSEST APPROVED HERO RECIPES FROM THIS PHOTOGRAPHER'S BANK (use as style/tonal anchor):\n"
        for ref in hero_refs:
            rag_ctx += (
                f"--- Approved Hero {ref['id']} (genre={ref['genre']}, look={ref['base_look']}, score={ref['score']}) ---\n"
                f"{ref['recipe_excerpt']}\n\n"
            )

    prompt = (
        f"{rag_ctx}"
        f"BASE LOOK ({base_name}):\n{json.dumps(base_look, indent=2)}\n\n"
        f"PHOTO ANALYSIS & EDIT PLAN:\n{json.dumps(analysis, indent=2)}\n\n"
        "Synthesize the tailored `autolab` look JSON now."
    )
    gen_config: dict[str, Any] = {
        "temperature": 0.2,
        "responseMimeType": "application/json",
    }
    if model.startswith(("gemini-2.5", "gemini-3", "gemini-4")):
        gen_config["thinkingConfig"] = {"thinkingBudget": 0}

    payload = {
        "systemInstruction": {"parts": [{"text": SYNTH_SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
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
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Gemini synth HTTP {e.code}: {body}") from None

    parts = ((data["candidates"][0].get("content") or {}).get("parts")) or []
    raw = "".join(p.get("text", "") for p in parts).strip()
    synthesized = json.loads(raw)
    synthesized["name"] = f"auto_{base_name}"
    return clamp_recipe(synthesized, base_look)
