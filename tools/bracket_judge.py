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

YOUR JOB — BE BRUTALLY HONEST & COMPARATIVE (BOLD CINEMA > TIMID NEUTRALITY!):
1. Compare `[A]`, `[B]`, `[C]` directly against `[REF]` and against EACH OTHER.
   - **ANTI-CLINICAL / CINEMATIC DRAMA MANDATE (STRICT SCORE CEILING <= 7.0!):** NEVER give `>= 8.0` to a timid, bright, clinical, "politely edited overcast RAW" look! If a variant is technically clean but still feels bright/high-key/uninspiring without unmistakable Kohki Yamaguchi / A24 film-still drama, sculpted light hierarchy, and emotional color separation, **CAP `winner_score <= 7.0`** and design bold surgical moves!
   - **LANDSCAPE / TWILIGHT CINEMA:** On moody alpine/overcast/twilight landscapes (like Banff), actively check and fix **horizon leveling** (`geometry.rotate_deg`: positive=CW if shoreline slopes UP-right, negative=CCW if DOWN-right — NEVER accept a tilted lake shoreline above 7.0!), push **moody low-key exposure** (`auto_exposure.ev_bias: -0.15 to -0.45`, `tone.shadow_lift <= 0.08`), heavy **top sky burn** (`local.sky_ev: -0.55 to -1.10`), **bottom foreground burn** (`local.fg_ev: -0.60 to -1.00`, `local.fg_start_y: 0.60`), and **inverse-subject background burn** (`local.bg_ev: -0.45 to -0.95`, darkens everything outside the focal sanctuary!) paired with a warm glowing focal anchor (`local.subject_cx/cy/ev/warmth`) so the boathouse/subject pops like a lantern in a dark blue-hour world!
   - **MIXED-LIGHT / NEON NIGHT PORTRAITS (STRICT SCORE CEILING <= 7.0 IF BACKGROUND OVERPOWERS FACE, SKIN IS MUDDY/TWO-TONE, OR HAIR/JACKET BLACKS ARE CRUSHED!):**
     - If a bright blown-out bokeh wall / storefront behind the subject is brighter than her face, **CAP `winner_score <= 7.0`** and aggressively burn the surroundings with **luminance-weighted inverse-subject background burn** (`local.bg_ev: -1.00 to -1.60` centered on her face/torso `local.subject_cx/cy`, `local.subject_radius: 0.30-0.36` so face + neck + chest stay one cohesive skin tone!) while lifting her cleanly (`local.subject_ev: +0.35 to +0.55`).
     - **SUPPLE 35MM SHADOWS MANDATE:** NEVER crush dark hair, headphones, or clothing into solid pitch-black blobs (`crushed_shadow_pct > 25%` caps score `<= 7.2`)! Keep `tone.black_point <= 0.010`, `tone.shadow_lift >= 0.14`, and `tone.contrast <= 1.16` so Vision3 500T shadow weave stays readable while `bg_ev` handles the bright background!
     - NEVER wash a night neon portrait in a muddy global warm/amber-brown cast that turns skin dull orange-tan and kills cool cyan/cobalt neon lights in the background! Keep `white_balance.temp_shift` crisp/cool (`-0.06 to -0.14`) so cool cyan/blue neon stays electric, skin stays clean luminous golden-peach (matching face to chest!), green arm spill is cut (`color.hsl.green.sat_scale: 0.40-0.60`), and tight specular bokeh gets real halation (`optics.halation_strength: 0.25-0.38`).
   - NEVER pick an edit that looks muddier, flatter, or worse-colored than `[REF]`! Watch for: crushed backlit architectural silhouettes, blown specular orbs/bulbs, or Vaseline-blur bloom.
   - Reward **selective channel separation** & **sculpted local light** over clumsy global exposure shifts.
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


def make_multilook_tournament(
    recipe_a: dict[str, Any],
    base_look_a: dict[str, Any],
    rec_look_name: str,
    analysis: dict[str, Any],
    load_base_look_fn,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """AutoLab v7.2 Zero-Reference Multi-Look Round-1 Tournament:
    Compete 3 genuinely distinct film base looks side-by-side against SOOC so gemini-4-neon picks
    the best visual foundation purely by eye — zero manual routing or reference lookup needed!"""
    sc = analysis.get("scene_context") or {}
    blob = " ".join([
        str(sc.get("genre", "")),
        str(sc.get("lighting", "")),
        str(sc.get("mood", "")),
        str(sc.get("subject", "")),
    ]).lower()

    is_portrait = "portrait" in blob
    is_night = any(k in blob for k in ("night", "neon", "dusk", "twilight", "izakaya", "headlight", "lamp", "club", "bar"))
    is_mist_land = any(k in blob for k in ("landscape", "mountain", "lake", "mist", "fog", "coast", "alpine", "nature", "bridge", "waterfall"))

    if is_portrait and is_night:
        pool = ["daniel_night_street", "brisker_2", "ks_mod_1", "kohki"]
    elif is_portrait:
        pool = ["brisker_2", "daniel_golden_hour", "ks_mod_1", "kohki"]
    elif is_night:
        pool = ["daniel_night_street", "brisker", "daniel_travel", "kohki"]
    elif is_mist_land:
        pool = ["daniel_travel", "landscape_natural", "brisker", "daniel_golden_hour"]
    else:
        pool = ["daniel_travel", "brisker", "brisker_2", "landscape_natural"]

    # Choose 2 distinct competing looks != rec_look_name
    competitors = [name for name in pool if name != rec_look_name][:2]
    if len(competitors) < 2:
        for fb in ("brisker_2", "daniel_travel", "daniel_golden_hour", "landscape_natural"):
            if fb != rec_look_name and fb not in competitors:
                competitors.append(fb)
            if len(competitors) >= 2:
                break

    loc_a = recipe_a.get("local") or {}
    geom_a = recipe_a.get("geometry") or {}
    recipes: dict[str, dict[str, Any]] = {"A": clamp_recipe(recipe_a, base_look_a)}
    base_looks: dict[str, dict[str, Any]] = {"A": base_look_a}
    look_names: dict[str, str] = {"A": rec_look_name}

    # For misty/alpine landscapes, ALWAYS pit Bold Kohki Twilight Cinema (on daniel_travel!) directly as slot B
    # so the judge sees real sculpted foreground burn + dramatic sky + warm focal glow side-by-side!
    if is_mist_land and not is_portrait:
        competitors = ["daniel_travel", "brisker" if rec_look_name != "brisker" else "landscape_natural"]

    for tag, lname in zip(("B", "C"), competitors):
        bl = load_base_look_fn(lname)
        cand = json.loads(json.dumps(bl))
        if geom_a:
            cand["geometry"] = dict(geom_a)
        # Transfer scene-specific subject/sky coordinates so all 3 looks compete fairly
        if loc_a:
            cand_loc = dict(cand.get("local") or {})
            for k in ("subject_cx", "subject_cy", "subject_radius"):
                if k in loc_a:
                    cand_loc[k] = loc_a[k]
            if is_portrait and float(loc_a.get("subject_ev", 0.0)) > 0.0:
                cand_loc["subject_ev"] = min(0.55, float(loc_a["subject_ev"]))
            cand["local"] = cand_loc
        # Bold Cinema Tournament Tuning so Round 1 genuinely competes rich film-still mood vs clean baseline:
        if is_portrait and is_night and tag == "B":
            # Wong Kar-wai / A24 Neon Cinema (v8.4): velvet ink-indigo blacks + electric cobalt-emerald neon + creamy peach-gold skin + silky tamed bokeh!
            cand = apply_recipe_patches(cand, {
                "white_balance.temp_shift": -0.11,
                "white_balance.tint_shift": -0.02,
                "local.bg_ev": -1.30,
                "local.subject_ev": 0.46,
                "local.subject_warmth": 0.0,
                "local.subject_radius": 0.35,
                "color.hsl.red.sat_scale": 0.68,
                "color.hsl.red.hue_shift": 11.0,
                "color.hsl.orange.sat_scale": 0.78,
                "color.hsl.orange.hue_shift": 4.0,
                "color.hsl.green.sat_scale": 0.45,
                "color.hsl.cyan.sat_scale": 1.34,
                "color.hsl.blue.sat_scale": 1.32,
                "split_tone.shadow_hue": 188.0,
                "split_tone.shadow_sat": 0.12,
                "split_tone.highlight_hue": 38.0,
                "split_tone.highlight_sat": 0.07,
                "optics.halation_strength": 0.32,
                "optics.halation_threshold": 0.74,
                "optics.vignette_strength": 0.22,
                "color.skin_protect": 0.92,
                "tone.contrast": 1.18,
                "tone.highlights": -0.45,
                "tone.shadow_lift": 0.12,
                "tone.black_point": 0.015,
            })
            lname = "wkw_neon_cinema"
        elif is_mist_land and not is_portrait and tag == "B":
            # Bold Kohki Low-Key Twilight Cinema (v8.4: airy p99~210 snow peaks, open textured emerald pines, glowing warm lantern halation!)
            cand = apply_recipe_patches(cand, {
                "auto_exposure.ev_bias": -0.04,
                "tone.contrast": 1.16,
                "tone.shadow_lift": 0.24,
                "tone.highlights": 0.22,
                "tone.dehaze": 0.18,
                "tone.black_point": 0.010,
                "tone.micro_contrast": 0.24,
                "local.sky_ev": -0.52,
                "local.sky_temp": -0.08,
                "local.sky_end_y": 0.38,
                "local.fg_ev": -0.85,
                "local.fg_start_y": 0.62,
                "local.bg_ev": -0.22,
                "local.subject_ev": 0.80,
                "local.subject_warmth": 0.45,
                "color.skin_protect": 0.25,
                "color.hsl.green.hue_shift": 10.0,
                "color.hsl.green.sat_scale": 1.34,
                "color.hsl.green.lum_shift": 0.10,
                "color.hsl.cyan.sat_scale": 1.28,
                "color.hsl.orange.sat_scale": 1.36,
                "color.hsl.red.sat_scale": 1.34,
                "split_tone.shadow_hue": 212.0,
                "split_tone.shadow_sat": 0.09,
                "split_tone.midtone_hue": 204.0,
                "split_tone.midtone_sat": 0.12,
                "optics.halation_strength": 0.30,
                "optics.halation_threshold": 0.68,
                "optics.vignette_strength": 0.20,
            })
            lname = "daniel_travel_cinema"
        elif lname == "daniel_travel" and is_mist_land and not is_portrait:
            cand = apply_recipe_patches(cand, {
                "split_tone.midtone_hue": 208.0,
                "split_tone.midtone_sat": 0.20,
                "split_tone.highlight_hue": 204.0,
                "split_tone.highlight_sat": 0.12,
            })
        recipes[tag] = clamp_recipe(cand, bl)
        base_looks[tag] = bl
        look_names[tag] = lname

    return recipes, base_looks, look_names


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

    is_portrait = "portrait" in blob
    is_portrait_high_dr = is_portrait and any(
        k in blob for k in ("harsh", "shade", "alley", "courtyard", "facade", "sunlit", "backlit", "tungsten", "neon", "night", "window", "contrast", "dark", "doorway")
    )
    is_night_specular = any(k in blob for k in ("night", "dusk", "headlight", "neon", "bulb", "izakaya", "lantern", "streetlamp", "twilight"))
    is_mist_water = any(k in blob for k in ("mist", "fog", "lake", "water", "rain", "coast", "bridge", "pavilion", "haze", "pond"))
    is_arch = any(k in blob for k in ("architecture", "skyscraper", "tower", "vessel", "building", "cityscape"))

    if is_portrait_high_dr:
        # Variant B: Proven Brisker-II High-DR Shaded Subject Rescue (gentle 1.06 contrast, strong shadow/highlight balance)
        patches_b = {
            "auto_exposure.ev_bias": round(float(ae.get("ev_bias", 0.20)) + 0.15, 3),
            "local.subject_ev": max(0.38, round(float((recipe_a.get("local") or {}).get("subject_ev", 0.0)) + 0.35, 3)),
            "local.subject_radius": 0.40,
            "tone.contrast": min(1.08, float(tn.get("contrast", 1.08))),
            "tone.highlights": min(-0.55, round(float(tn.get("highlights", -0.20)) - 0.40, 3)),
            "tone.shadow_lift": max(0.58, round(float(tn.get("shadow_lift", 0.25)) + 0.32, 3)),
            "tone.black_point": 0.006,
            "color.skin_protect": 0.88,
            "optics.vignette_strength": round(float(op.get("vignette_strength", 0.10)) * 0.35, 3),
        }
        # Variant C: Airy Editorial Summer Film (luminous sunlit glow + clean open-shade skin)
        patches_c = {
            "auto_exposure.ev_bias": round(float(ae.get("ev_bias", 0.20)) + 0.28, 3),
            "local.subject_ev": max(0.28, round(float((recipe_a.get("local") or {}).get("subject_ev", 0.0)) + 0.25, 3)),
            "local.subject_radius": 0.38,
            "tone.contrast": min(1.10, float(tn.get("contrast", 1.10))),
            "tone.highlights": min(-0.45, round(float(tn.get("highlights", -0.20)) - 0.30, 3)),
            "tone.shadow_lift": max(0.48, round(float(tn.get("shadow_lift", 0.25)) + 0.22, 3)),
            "tone.black_point": 0.008,
            "color.skin_protect": 0.92,
            "color.hsl.orange.sat_scale": min(0.96, round(float((hsl.get("orange") or {}).get("sat_scale", 1.0)) * 0.90, 3)),
            "color.hsl.red.sat_scale": min(0.96, round(float((hsl.get("red") or {}).get("sat_scale", 1.0)) * 0.90, 3)),
            "optics.vignette_strength": round(float(op.get("vignette_strength", 0.10)) * 0.45, 3),
        }
    elif is_night_specular:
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
        # Variant B: True Daniel West-Lake Celadon / Jade-Teal Mist (206-208deg OKLab so B >= G) & Deep Forest Greens
        patches_b = {
            "auto_exposure.ev_bias": round(float(ae.get("ev_bias", 0.10)) + 0.10, 3),
            "white_balance.temp_shift": round(float((recipe_a.get("white_balance") or {}).get("temp_shift", -0.025)) - 0.045, 4),
            "split_tone.midtone_hue": 208.0,
            "split_tone.midtone_sat": 0.24,
            "split_tone.highlight_hue": 204.0,
            "split_tone.highlight_sat": 0.14,
            "color.hsl.green.lum_shift": round(float((hsl.get("green") or {}).get("lum_shift", -0.10)) - 0.06, 3),
            "color.hsl.cyan.sat_scale": round(float((hsl.get("cyan") or {}).get("sat_scale", 1.18)) + 0.12, 3),
            "tone.micro_contrast": round(float(tn.get("micro_contrast", 0.16)) + 0.07, 3),
        }
        # Variant C: Subtle Cool Celadon & Crisp High-DR Atmospheric Separation
        patches_c = {
            "auto_exposure.ev_bias": round(float(ae.get("ev_bias", 0.10)) + 0.16, 3),
            "white_balance.temp_shift": round(float((recipe_a.get("white_balance") or {}).get("temp_shift", -0.025)) - 0.025, 4),
            "tone.contrast": round(float(tn.get("contrast", 1.14)) + 0.07, 3),
            "tone.black_point": 0.020,
            "split_tone.midtone_hue": 206.0,
            "split_tone.midtone_sat": 0.16,
            "split_tone.highlight_hue": 202.0,
            "split_tone.highlight_sat": 0.10,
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
    tile_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compare 3 rendered variants side-by-side against REF using gemini-4-neon."""
    api_key = load_api_key()
    sheet_bytes = build_bracket_sheet(
        ref_bytes,
        f"[REF] {ref_label}",
        [(f"[{tag}] {tile_labels[tag]}" if tile_labels and tag in tile_labels else f"[{tag}]", img_b) for tag, img_b, _ in variants],
    )
    b64_sheet = base64.b64encode(sheet_bytes).decode("ascii")

    scopes_summary = {}
    compact_recipes = {}
    for tag, img_b, rec in variants:
        scopes_summary[tag] = compute_edit_scopes(img_b, rec)
        compact_recipes[tag] = {
            k: rec.get(k)
            for k in ("auto_exposure", "white_balance", "tone", "split_tone", "optics", "local", "geometry")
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

    from agy_backend import call_agy_json

    user_parts = [
        {"text": "2x2 Side-by-Side Bracket Sheet ([REF] top-left, [A] top-right, [B] bottom-left, [C] bottom-right):"},
        {"inlineData": {"mimeType": "image/jpeg", "data": b64_sheet}},
        {"text": prompt},
    ]
    return call_agy_json(
        BRACKET_JUDGE_SYSTEM_PROMPT,
        user_parts,
        model=model,
        thinking_level="medium",
        timeout=180,
    )
