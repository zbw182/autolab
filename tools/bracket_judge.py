#!/usr/bin/env python3
"""AutoLab v6: Parallel 3-Variant Bracketing + Side-by-Side gemini-4-neon Pairwise Judge.

North Star: Kohki Yamaguchi luminous film storytelling blended with Daniel's
@danielzhengphotography signature color DNA.
"""

import base64
import io
import json
import urllib.error
import urllib.request
from typing import Any

from PIL import Image, ImageDraw

from hero_bank import load_taste_rules
from photo_analyzer import DEFAULT_MODEL, load_api_key
from photo_critiquer import apply_recipe_patches, compute_edit_scopes
from recipe_synthesizer import clamp_recipe

BRACKET_JUDGE_SYSTEM_PROMPT = """You are a world-class Master Colorist & Photo Editor judging a 2x2 side-by-side grading bracket.

NORTH STAR AESTHETIC: **Kohki Yamaguchi** — luminous, poetic, cinematic film storytelling with effortless light separation, airy glowing highlights, anchored clean blacks, natural/flattering skin tones, and refined color harmony (blended with the photographer's signature aqua-teal/molten-gold/olive-pine palette when appropriate).

You are shown ONE 2x2 labeled comparison sheet:
- Top-left `[REF]`: Either `SOOC` (Round 1) or `R1_WINNER` (Round 2)
- Top-right `[A]`, Bottom-left `[B]`, Bottom-right `[C]`: Three real rendered `autolab` variants, along with their exact pixel scopes (`p02..p98`, clipping, subject luma) and key parameters.

YOUR JOB — BE BRUTALLY HONEST & COMPARATIVE:
1. Compare `[A]`, `[B]`, `[C]` directly against `[REF]` and against EACH OTHER.
   - NEVER pick an edit that looks muddier, flatter, more underexposed, more crushed, or worse-colored than `[REF]`!
   - Watch specifically for: dingy grey roofs/whites, globally underexposed subjects, crushed pine/hair shadows, **crushed backlit architectural silhouettes** (losing facade/copper detail that was visible in SOOC), **blown specular light sources** (turning clean SOOC sun orbs, bare bulbs, or car headlights into jagged flat white blobs), **muddy olive/warm-gray mist or water** (should stay cool luminous jade-teal on misty water scenes), **flat untouched overcast midtones** (overcast scenes MUST get anchored blacks + crisp micro-contrast), jaundiced orange/muddy brown skin, Vaseline-blur bloom, or cyan-tinted snow.
   - Reward **selective channel separation** (e.g. darkening pine `green.lum` while brightening glacial `cyan.lum` and warm `orange.lum` timber/skin) over clumsy global exposure/vignette crushes.
2. Pick the SINGLE BEST frame: `"A"`, `"B"`, `"C"` (or `"REF"` in Round 2 if none of A/B/C beat the Round 1 winner!).
3. Score the winner ruthlessly from 1.0–10.0 (`>= 9.0` = genuinely gallery/IG-ready, clearly beats SOOC, zero glaring flaws).
4. Whenever `winner_score < 9.0` (on ANY round!), you MUST design **3 distinct, surgical sparse dot-path patch variants** (`R1`, `R2`, `R3`) to apply on top of the current winner in the next round to fix every single item in `remaining_flaws`:
   - `R1`: Conservative surgical polish (fixing the #1 flaw cleanly)
   - `R2`: Bolder luminous / high-DR push (stronger light separation & pop)
   - `R3`: Selective HSL / local-mask / split-tone move (e.g. channel luminance/sat tweaks + targeted subject dodge/centering or jade-teal mist polish)
   Each patch is a flat JSON map of dot-path keys (e.g. `{"auto_exposure.ev_bias": 0.30, "tone.contrast": 1.22, "color.hsl.cyan.lum_shift": 0.14, "local.subject_cy": 0.43}`). Never touch `curves` or `calibration`.

Return ONLY valid JSON:
{
  "winner": "B",
  "winner_score": 8.6,
  "pass": false,
  "ranking": ["B", "A", "C"],
  "verdict": "1-2 crisp sentences comparing A, B, C vs REF and explaining why the winner won.",
  "remaining_flaws": ["specific visual flaw 1", "..."],
  "next_variants": {
    "R1": {"tone.contrast": 1.18},
    "R2": {"auto_exposure.ev_bias": 0.32, "optics.vignette_strength": 0.02},
    "R3": {"color.hsl.green.lum_shift": -0.10, "color.hsl.cyan.lum_shift": 0.14, "local.subject_ev": 0.28}
  }
}"""


def build_bracket_sheet(
    ref_bytes: bytes,
    ref_label: str,
    variants: list[tuple[str, bytes]],
) -> bytes:
    """Build a crisp 2x2 labeled comparison sheet: [REF] | [A] / [B] | [C]."""
    tiles_in = [(ref_label, ref_bytes)] + list(variants[:3])
    tw, th, bar = 740, 740, 34
    # Infer aspect from first variant
    first_im = Image.open(io.BytesIO(variants[0][1])).convert("RGB")
    first_im.thumbnail((tw, th), Image.Resampling.LANCZOS)
    cell_w, cell_h = first_im.size

    sheet = Image.new("RGB", (cell_w * 2 + 6, (cell_h + bar) * 2 + 6), (12, 12, 12))
    for i, (label, img_bytes) in enumerate(tiles_in):
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (cell_w, cell_h + bar), (20, 20, 20))
        tile.paste(im, ((cell_w - im.width) // 2, (cell_h - im.height) // 2))
        draw = ImageDraw.Draw(tile)
        draw.rectangle([0, cell_h, cell_w, cell_h + bar], fill=(8, 8, 8))
        color = (255, 220, 120) if i == 0 else (245, 245, 245)
        draw.text((12, cell_h + 9), label, fill=color)
        r, c = divmod(i, 2)
        sheet.paste(tile, (c * (cell_w + 6), r * (cell_h + bar + 6)))

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=89)
    return buf.getvalue()


def make_initial_bracket(
    recipe_a: dict[str, Any],
    base_look: dict[str, Any],
    analysis: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Create 3 scene-aware, defect-targeted Round-1 variants from the initial synthesized recipe."""
    ae = recipe_a.get("auto_exposure") or {}
    tn = recipe_a.get("tone") or {}
    op = recipe_a.get("optics") or {}
    co = recipe_a.get("color") or {}
    hsl = co.get("hsl") or {}
    st = recipe_a.get("split_tone") or {}

    blob = " ".join([
        str((analysis or {}).get("genre", "")),
        str((analysis or {}).get("lighting", "")),
        str((analysis or {}).get("mood", "")),
        str((analysis or {}).get("subject", "")),
    ]).lower()

    is_night_specular = any(k in blob for k in ("night", "dusk", "headlight", "neon", "bulb", "izakaya", "lantern", "streetlamp", "twilight"))
    is_mist_water = any(k in blob for k in ("mist", "fog", "lake", "water", "rain", "coast", "bridge", "pavilion", "haze", "pond"))
    is_arch = any(k in blob for k in ("architecture", "skyscraper", "tower", "vessel", "building", "cityscape"))

    if is_night_specular:
        # Variant B: Tight-Optics Specular-Safe & Clean Shadows (shrinks headlight/bulb bloom radius + lifts darks)
        patches_b = {
            "tone.highlight_rolloff": min(0.74, round(float(tn.get("highlight_rolloff", 0.35)) + 0.20, 3)),
            "tone.highlights": max(-0.85, round(float(tn.get("highlights", -0.10)) - 0.35, 3)),
            "tone.shadow_lift": round(float(tn.get("shadow_lift", 0.08)) + 0.18, 3),
            "optics.bloom_strength": round(float(op.get("bloom_strength", 0.05)) * 0.18, 3),
            "optics.bloom_radius": round(float(op.get("bloom_radius", 26.0)) * 0.40, 2),
            "optics.halation_strength": round(float(op.get("halation_strength", 0.04)) * 0.35, 3),
            "optics.halation_threshold": 0.94,
            "optics.vignette_strength": round(float(op.get("vignette_strength", 0.12)) * 0.50, 3),
        }
        # Variant C: Cinematic Warm-vs-Cool Dusk Pop (tight bloom + rich twilight shadows & taxi amber)
        patches_c = {
            "tone.highlight_rolloff": min(0.70, round(float(tn.get("highlight_rolloff", 0.35)) + 0.15, 3)),
            "tone.highlights": max(-0.75, round(float(tn.get("highlights", -0.10)) - 0.25, 3)),
            "tone.contrast": round(float(tn.get("contrast", 1.14)) + 0.06, 3),
            "tone.shadow_lift": round(float(tn.get("shadow_lift", 0.08)) + 0.12, 3),
            "tone.micro_contrast": round(float(tn.get("micro_contrast", 0.15)) + 0.06, 3),
            "optics.bloom_strength": round(float(op.get("bloom_strength", 0.05)) * 0.25, 3),
            "optics.bloom_radius": round(float(op.get("bloom_radius", 26.0)) * 0.45, 2),
            "optics.halation_threshold": 0.92,
            "color.hsl.orange.sat_scale": round(float((hsl.get("orange") or {}).get("sat_scale", 1.05)) + 0.08, 3),
            "split_tone.shadow_hue": 205.0,
            "split_tone.shadow_sat": max(0.09, round(float(st.get("shadow_sat", 0.05)) + 0.05, 3)),
        }
    elif is_mist_water and not is_arch:
        # Variant B: True Daniel West-Lake Celadon / Jade-Teal Mist & Deep Forest Greens (keeps sky airy!)
        patches_b = {
            "auto_exposure.ev_bias": round(float(ae.get("ev_bias", 0.10)) + 0.12, 3),
            "white_balance.temp_shift": round(float((recipe_a.get("white_balance") or {}).get("temp_shift", -0.025)) - 0.045, 4),
            "split_tone.midtone_hue": 184.0,
            "split_tone.midtone_sat": 0.22,
            "split_tone.highlight_hue": 186.0,
            "split_tone.highlight_sat": 0.12,
            "color.hsl.green.lum_shift": round(float((hsl.get("green") or {}).get("lum_shift", -0.10)) - 0.06, 3),
            "color.hsl.cyan.sat_scale": round(float((hsl.get("cyan") or {}).get("sat_scale", 1.18)) + 0.12, 3),
            "tone.micro_contrast": round(float(tn.get("micro_contrast", 0.16)) + 0.07, 3),
        }
        # Variant C: Subtle Cool Jade & Crisp High-DR Atmospheric Separation
        patches_c = {
            "auto_exposure.ev_bias": round(float(ae.get("ev_bias", 0.10)) + 0.18, 3),
            "white_balance.temp_shift": round(float((recipe_a.get("white_balance") or {}).get("temp_shift", -0.025)) - 0.025, 4),
            "tone.contrast": round(float(tn.get("contrast", 1.14)) + 0.07, 3),
            "tone.shadow_lift": round(float(tn.get("shadow_lift", 0.06)) + 0.12, 3),
            "split_tone.midtone_hue": 182.0,
            "split_tone.midtone_sat": 0.14,
            "split_tone.highlight_hue": 184.0,
            "split_tone.highlight_sat": 0.09,
            "optics.vignette_strength": round(float(op.get("vignette_strength", 0.12)) * 0.45, 3),
        }
    elif is_arch:
        # Variant B: Real Post-AgX Shadow-Detail Recovery & Airy Luminous Fog (recovers dark glass mullions!)
        patches_b = {
            "auto_exposure.ev_bias": round(float(ae.get("ev_bias", 0.05)) + 0.22, 3),
            "tone.shadow_lift": round(float(tn.get("shadow_lift", 0.06)) + 0.34, 3),
            "tone.black_point": 0.006,
            "tone.contrast": max(1.02, round(float(tn.get("contrast", 1.14)) - 0.04, 3)),
            "optics.vignette_strength": round(float(op.get("vignette_strength", 0.12)) * 0.25, 3),
        }
        # Variant C: Crisp Editorial Slate with Clean Shadow Lift & Micro-Contrast
        patches_c = {
            "auto_exposure.ev_bias": round(float(ae.get("ev_bias", 0.05)) + 0.14, 3),
            "tone.contrast": round(float(tn.get("contrast", 1.14)) + 0.05, 3),
            "tone.shadow_lift": round(float(tn.get("shadow_lift", 0.06)) + 0.24, 3),
            "tone.black_point": 0.009,
            "tone.micro_contrast": round(float(tn.get("micro_contrast", 0.16)) + 0.08, 3),
            "color.hsl.orange.sat_scale": round(float((hsl.get("orange") or {}).get("sat_scale", 1.10)) + 0.08, 3),
            "optics.vignette_strength": round(float(op.get("vignette_strength", 0.12)) * 0.45, 3),
        }
    else:
        # Variant B: Luminous & Airy (fixes dim/heavy/vignetted renders)
        patches_b = {
            "auto_exposure.ev_bias": round(float(ae.get("ev_bias", 0.0)) + 0.25, 3),
            "tone.highlights": round(float(tn.get("highlights", 0.0)) + 0.10, 3),
            "tone.shadow_lift": round(float(tn.get("shadow_lift", 0.1)) + 0.08, 3),
            "optics.vignette_strength": round(float(op.get("vignette_strength", 0.1)) * 0.35, 3),
            "color.hsl.orange.lum_shift": round(float((hsl.get("orange") or {}).get("lum_shift", 0.0)) + 0.04, 3),
        }
        # Variant C: Punchy Channel-Separated (fixes flat low-DR renders)
        patches_c = {
            "tone.contrast": round(float(tn.get("contrast", 1.1)) + 0.09, 3),
            "tone.black_point": round(float(tn.get("black_point", 0.008)) + 0.009, 4),
            "tone.micro_contrast": round(float(tn.get("micro_contrast", 0.1)) + 0.06, 3),
            "color.hsl.green.lum_shift": round(float((hsl.get("green") or {}).get("lum_shift", 0.0)) - 0.05, 3),
            "color.hsl.cyan.lum_shift": round(float((hsl.get("cyan") or {}).get("lum_shift", 0.0)) + 0.06, 3),
            "color.hsl.orange.sat_scale": round(float((hsl.get("orange") or {}).get("sat_scale", 1.0)) + 0.06, 3),
            "optics.vignette_strength": round(float(op.get("vignette_strength", 0.1)) * 0.5, 3),
        }

    return {
        "A": clamp_recipe(recipe_a, base_look),
        "B": clamp_recipe(apply_recipe_patches(recipe_a, patches_b), base_look),
        "C": clamp_recipe(apply_recipe_patches(recipe_a, patches_c), base_look),
    }


def judge_bracket(
    ref_bytes: bytes,
    ref_label: str,
    variants: list[tuple[str, bytes, dict[str, Any]]],
    analysis: dict[str, Any],
    round_num: int,
    model: str = DEFAULT_MODEL,
    max_rounds: int = 4,
    target_score: float = 9.0,
) -> dict[str, Any]:
    """Compare 3 rendered variants side-by-side against REF using gemini-4-neon."""
    api_key = load_api_key()
    sheet_bytes = build_bracket_sheet(
        ref_bytes,
        f"[REF] {ref_label}",
        [(f"[{tag}]", img_b) for tag, img_b, _ in variants],
    )
    b64_sheet = base64.b64encode(sheet_bytes).decode("ascii")

    scopes_summary = {}
    compact_recipes = {}
    for tag, img_b, rec in variants:
        scopes_summary[tag] = compute_edit_scopes(img_b, rec)
        compact_recipes[tag] = {
            k: rec.get(k)
            for k in ("auto_exposure", "white_balance", "tone", "split_tone", "optics", "local")
            if k in rec
        }

    taste = load_taste_rules()
    taste_blk = f"PHOTOGRAPHER TASTE RULES:\n{taste}\n\n" if taste else ""
    prompt = (
        f"ROUND: {round_num} of {max_rounds}\n"
        f"TOP-LEFT [REF]: {ref_label}\n"
        f"{taste_blk}"
        f"SCENE CONTEXT:\n{json.dumps(analysis.get('scene_context') or {}, indent=2)}\n\n"
        f"PIXEL SCOPES FOR [A], [B], [C]:\n{json.dumps(scopes_summary, indent=2)}\n\n"
        f"KEY PARAMETERS FOR [A], [B], [C]:\n{json.dumps(compact_recipes, indent=2)}\n\n"
        "Inspect the 2x2 sheet ruthlessly, pick the best frame, score it honestly, and "
        + (
            f"provide 3 bold, surgical Round-{round_num + 1} patch variants (R1, R2, R3) if score < {target_score:.1f} "
            f"to fix EVERY remaining flaw and push the grade to >= {target_score:.1f}/10."
            if round_num < max_rounds
            else "return the final winning verdict (set next_variants to {})."
        )
    )

    gen_config: dict[str, Any] = {
        "temperature": 0.15,
        "responseMimeType": "application/json",
    }
    if model.startswith(("gemini-3", "gemini-4")):
        gen_config["thinkingConfig"] = {"thinkingLevel": "MEDIUM"}

    payload = {
        "systemInstruction": {"parts": [{"text": BRACKET_JUDGE_SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "2x2 Side-by-Side Bracket Sheet ([REF] top-left, [A] top-right, [B] bottom-left, [C] bottom-right):"},
                    {"inlineData": {"mimeType": "image/jpeg", "data": b64_sheet}},
                    {"text": prompt},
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
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Gemini bracket judge HTTP {e.code}: {body}") from None

    parts = ((data["candidates"][0].get("content") or {}).get("parts")) or []
    raw = "".join(p.get("text", "") for p in parts).strip()
    return json.loads(raw)
