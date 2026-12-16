#!/usr/bin/env python3
"""Context-aware RAW Photo Analyzer (Piece 1 of the zero-prompt autolab workflow).

Combines:
  1. Fast embedded preview + EXIF extraction via `rawcat` (~50ms)
  2. Scene-referred linear RAW telemetry via `autolab inspect --half-size --json-out` (~1.8s)
  3. Multimodal editorial/colorist vision analysis via Gemini Flash (`gemini-3.8-flash`)

Outputs a structured JSON edit plan (or concise human-readable report) with:
  - scene_context (genre, subject, lighting, atmosphere, dominant colors, mood)
  - raw_diagnosis (exposure, dynamic range/mist, WB, sharpness, risks to avoid)
  - basic_adjustments (concrete autolab parameter targets + rationale)
  - creative_direction (recommended look, color story, HSL focus, optics, pro summary)

Zero external Python dependencies (stdlib only).
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "gemini-3.8-flash"
FALLBACK_ENV_FILES = [
    Path("/root/Projects/autolab/.env"),
    Path("/root/Projects/agy-telegram-bot/.env"),
]

SYSTEM_PROMPT = """You are a master editorial photographer and film colorist analyzing a RAW photograph before grading it in `autolab` (a scene-referred RAW darkroom).

You are given:
1. A preview image of the photo.
2. Camera EXIF metadata (camera, lens, focal length, aperture, shutter, ISO, date).
3. Objective linear RAW sensor telemetry from `autolab inspect` (regime, median_luma, p01..p995, dynamic_range_stops, clipped_highlight_pct, crushed_shadow_pct, sharpness_score, wb_gains, naive recommended_ev).

CRITICAL COLORIST RULES:
- Understand the *intent* and *atmosphere* of the scene before recommending adjustments.
- Watch out for low-DR misty/foggy/overcast scenes (e.g. dynamic_range_stops < 6.0): naive auto-EV often over-lifts them, and heavy shadow_lift / matte_lift / bloom turns mist into muddy gray fog. Recommend anchoring blacks (`black_point: 0.01–0.025`, negative/zero `shadow_lift`, very low `matte_lift`), cutting haze with `contrast` + `micro_contrast`, and keeping bloom subtle.
- Watch out for high-contrast / backlit / golden-hour / night scenes: protect specular highlights (`highlight_rolloff`, `highlight_protect`) and keep deep night shadows rich instead of noisy gray.
- Protect human skin tones whenever a person is present (`skin_protect: 0.80–0.90`).
- Available `autolab` base looks — **ROUTE BY GENRE (NEVER force urban street presets onto nature/alpine landscapes!)**:
  - `daniel_golden_hour`: **MANDATORY default for sunny, golden-hour, sunset, backlit, and warm outdoor portraits** — authentic `@danielzhengphotography` DNA (high-key glowing creamy-white to `170°` pastel-aqua sky, molten golden-orange sunlit field, luminous peach skin, deep warm-anchored blacks, dreamy backlit bloom, zero vignette).
  - `daniel_travel`: **MANDATORY default for daylight travel, alpine/mountain, lake, coastal, mist, and architectural landscapes** — authentic `@danielzhengphotography` travel DNA (deep anchored blacks, luminous airy aqua-tinted water/mist, moody darkened olive foliage, blazing rust/amber/crimson accents, crisp foreground micro-contrast).
  - `daniel_night_street`: **MANDATORY default for Tokyo/urban night street, neon, izakaya, and blue-hour cityscapes** — authentic `@danielzhengphotography` night DNA (lifted pine-teal film-matte blacks, electric cyan/teal neon, blazing crimson & molten amber pops, controlled specular bloom).
  - `landscape_natural`: Fallback ultra-neutral Provia/Portra landscape look when zero aqua/teal styling is desired.
  - `kohki`: Kohki KS Classic I — signature luminous Japanese film look for **overcast/shaded portraits & urban/daylight street**
  - `ks_classic_2` / `ks_classic_3`: Richer/punchier Kohki film look for **urban street & moody editorial scenes** (NEVER use on alpine lakes/forests/snow or sunny golden-hour portraits!)
  - `ks_mod_1` / `ks_mod_2`: Modern clean/moody Kohki for **shaded portraits & urban travel**
  - `brisker` / `brisker_2`: Kohki Brisker — cool, crisp, moody **urban architecture / blue-hour city / rainy street / shaded courtyard portraits** (NEVER use on green forests/turquoise lakes or warm golden-hour portraits!)
  - (Only use `halsbana` or `mighty` for extreme neon/night club scenes.)

Parameter ranges for `basic_adjustments` (direct `autolab` YAML mapping):
- `ev_bias`: -1.5 to +1.5 (offset applied on top of auto-exposure; use negative values like -0.4 to -0.7 if naive auto-EV would over-brighten a moody/misty scene)
- `contrast`: 0.90 to 1.40 (1.0 = neutral, 1.20-1.32 = punchy filmic contrast)
- `black_point`: 0.0 to 0.04 (0.015-0.025 anchors hazy blacks cleanly)
- `shadow_lift`: -0.10 to +0.15 (negative deepens shadows, positive lifts crushed shadows)
- `matte_lift`: 0.0 to 0.03 (0.004-0.010 for subtle film toe; avoid >0.015 on misty scenes)
- `highlight_rolloff`: 0.20 to 0.70 (higher = softer highlight compression)
- `micro_contrast`: 0.0 to 0.25 (local clarity / dehaze punch)
- `temp_shift`: -0.20 (cooler) to +0.20 (warmer)
- `tint_shift`: -0.15 (greener/emerald) to +0.15 (magenta)

Return ONLY a valid JSON object matching the exact schema below (no markdown fences, no commentary):
{
  "scene_context": {
    "genre": "string (e.g. environmental_portrait, street_night, landscape_misty, travel_documentary, architecture)",
    "subject": "string describing main subject, placement, and whether skin tones are present",
    "lighting": "string describing light quality, direction, time of day, weather/atmosphere",
    "dominant_colors": ["string", "..."],
    "mood": "string describing emotional/visual atmosphere",
    "has_visible_sky": true
  },
  "raw_diagnosis": {
    "exposure_assessment": "string",
    "contrast_and_atmosphere": "string",
    "white_balance_assessment": "string",
    "dynamic_range_notes": "string",
    "risks_to_avoid": ["string", "..."]
  },
  "basic_adjustments": {
    "ev_bias": 0.0,
    "contrast": 1.15,
    "black_point": 0.01,
    "shadow_lift": 0.0,
    "matte_lift": 0.008,
    "highlight_rolloff": 0.40,
    "micro_contrast": 0.08,
    "temp_shift": 0.0,
    "tint_shift": 0.0,
    "rationale": "concise 1-2 sentence explanation of the basic tonal & WB corrections"
  },
  "creative_direction": {
    "recommended_base_look": "halsbana|mighty|kohki|balmy|brisker|neutral_film",
    "why_this_look": "string",
    "color_story": "string describing shadow/midtone/highlight palette & color separation",
    "hsl_focus": ["string (e.g. Deepen reds for richer crimson foliage)", "..."],
    "optics_guidance": {
      "halation": "string",
      "bloom": "string",
      "grain": "string",
      "vignette": "string"
    },
    "summary_recommendations": ["3 to 5 crisp, actionable pro editing recommendations"]
  }
}"""


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    for env_path in FALLBACK_ENV_FILES:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("GEMINI_API_KEY="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    raise RuntimeError("Missing GEMINI_API_KEY (set env var or add to .env)")


def extract_preview_and_exif(photo_path: Path, max_width: int = 1024) -> tuple[bytes, str]:
    """Use rawcat to get a fast oriented PNG preview + EXIF metadata line."""
    import re
    res = subprocess.run(
        ["rawcat", "--stdout-png", "-w", str(max_width), "--no-cache", str(photo_path)],
        capture_output=True,
        timeout=30,
    )
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"rawcat failed: {res.stderr.decode('utf-8', errors='replace').strip()}")
    # Fast EXIF metadata line via rawcat -i
    exif_res = subprocess.run(
        ["rawcat", "-i", "--protocol", "blocks", "-c", "10", "--no-cache", str(photo_path)],
        capture_output=True,
        timeout=15,
    )
    exif_raw = exif_res.stderr.decode("utf-8", errors="replace").strip()
    exif_clean = re.sub(r"\x1b\[[0-9;]*m", "", exif_raw).strip()
    return res.stdout, exif_clean


def run_autolab_inspect(photo_path: Path) -> dict:
    """Run autolab inspect --half-size --json-out for objective linear RAW telemetry."""
    res = subprocess.run(
        ["autolab", "inspect", "--half-size", "--json-out", str(photo_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res.returncode != 0:
        raise RuntimeError(f"autolab inspect failed: {res.stderr.strip() or res.stdout.strip()}")
    return json.loads(res.stdout)


def call_gemini_analyzer(
    png_bytes: bytes,
    exif_line: str,
    inspect_data: dict,
    api_key: str,
    model: str = DEFAULT_MODEL,
) -> dict:
    b64_png = base64.b64encode(png_bytes).decode("ascii")
    user_context = (
        f"FILE: {inspect_data.get('metadata', {}).get('filename', 'unknown')}\n"
        f"EXIF LINE: {exif_line or '(unavailable)'}\n"
        f"LINEAR RAW TELEMETRY (autolab inspect):\n"
        f"{json.dumps(inspect_data.get('analysis', {}), indent=2)}\n\n"
        "Analyze this photograph and return the complete JSON edit plan."
    )
    gen_config: dict = {
        "temperature": 0.2,
        "responseMimeType": "application/json",
    }
    if model.startswith(("gemini-2.5", "gemini-3", "gemini-4")):
        gen_config["thinkingConfig"] = {"thinkingBudget": 0}

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_context},
                    {"inlineData": {"mimeType": "image/png", "data": b64_png}},
                ],
            }
        ],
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
        raise RuntimeError(f"Gemini API HTTP {e.code}: {body}") from None

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini API returned no candidates")
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    raw_text = "".join(p.get("text", "") for p in parts).strip()
    return json.loads(raw_text)


def format_human_report(result: dict) -> str:
    sc = result.get("scene_context", {})
    rd = result.get("raw_diagnosis", {})
    ba = result.get("basic_adjustments", {})
    cd = result.get("creative_direction", {})
    meta = result.get("telemetry", {})
    an = meta.get("analysis", {})

    lines = [
        f"=== PHOTO ANALYSIS: {meta.get('metadata', {}).get('filename', result.get('source', ''))} ===",
        f"EXIF: {result.get('exif', 'n/a')}",
        f"RAW: regime={an.get('regime')} | DR={an.get('dynamic_range_stops')} stops | "
        f"median={an.get('median_luma')} | clip_hi={an.get('clipped_highlight_pct')}% | "
        f"crush_sh={an.get('crushed_shadow_pct')}% | naive_ev={an.get('recommended_ev')}",
        "",
        "[SCENE CONTEXT]",
        f"  Genre:    {sc.get('genre')}",
        f"  Subject:  {sc.get('subject')}",
        f"  Lighting: {sc.get('lighting')}",
        f"  Mood:     {sc.get('mood')}",
        f"  Colors:   {', '.join(sc.get('dominant_colors', []))}",
        "",
        "[RAW DIAGNOSIS]",
        f"  Exposure: {rd.get('exposure_assessment')}",
        f"  Contrast: {rd.get('contrast_and_atmosphere')}",
        f"  WB:       {rd.get('white_balance_assessment')}",
        f"  Avoid:    {'; '.join(rd.get('risks_to_avoid', []))}",
        "",
        "[BASIC ADJUSTMENTS (autolab targets)]",
        f"  ev_bias={ba.get('ev_bias')} | contrast={ba.get('contrast')} | "
        f"black_point={ba.get('black_point')} | shadow_lift={ba.get('shadow_lift')} | "
        f"matte_lift={ba.get('matte_lift')}",
        f"  highlight_rolloff={ba.get('highlight_rolloff')} | micro_contrast={ba.get('micro_contrast')} | "
        f"temp={ba.get('temp_shift')} | tint={ba.get('tint_shift')}",
        f"  Why: {ba.get('rationale')}",
        "",
        "[CREATIVE DIRECTION]",
        f"  Base Look:   {cd.get('recommended_base_look')} — {cd.get('why_this_look')}",
        f"  Color Story: {cd.get('color_story')}",
        "  HSL Focus:",
    ]
    for h in cd.get("hsl_focus", []):
        lines.append(f"    - {h}")
    og = cd.get("optics_guidance", {})
    lines.append(
        f"  Optics: halation={og.get('halation')} | bloom={og.get('bloom')} | "
        f"grain={og.get('grain')} | vignette={og.get('vignette')}"
    )
    lines.append("  Actionable Plan:")
    for rec in cd.get("summary_recommendations", []):
        lines.append(f"    * {rec}")
    return "\n".join(lines)


def analyze_photo(photo_path: Path, model: str = DEFAULT_MODEL) -> dict:
    t0 = time.time()
    api_key = load_api_key()
    png_bytes, exif_line = extract_preview_and_exif(photo_path)
    inspect_data = run_autolab_inspect(photo_path)
    ai_plan = call_gemini_analyzer(png_bytes, exif_line, inspect_data, api_key, model=model)
    elapsed = round(time.time() - t0, 2)
    return {
        "schema_version": "1.0",
        "source": str(photo_path.resolve()),
        "model": model,
        "elapsed_seconds": elapsed,
        "exif": exif_line,
        "telemetry": inspect_data,
        **ai_plan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Context-aware RAW Photo Analyzer (Piece 1 of zero-prompt autolab workflow)."
    )
    parser.add_argument("photo", type=Path, help="Path to RAW (.ARW, etc.) or image file")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL})")
    parser.add_argument("--json", action="store_true", help="Print full structured JSON to stdout")
    parser.add_argument("-o", "--out", type=Path, help="Optional path to save the analysis JSON")
    args = parser.parse_args()

    if not args.photo.exists():
        print(f"Error: file not found: {args.photo}", file=sys.stderr)
        sys.exit(1)

    result = analyze_photo(args.photo, model=args.model)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_human_report(result))


if __name__ == "__main__":
    main()
