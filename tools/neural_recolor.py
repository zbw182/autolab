#!/usr/bin/env python3
"""AutoLab v10.0 Semantic Neural Color Pass (Nano Banana via local `agy` CLI, $0 quota).

Takes AutoLab's leveled 1600px v9.1 edit and runs a pixel-aligned Huedini-style
semantic color & lighting refinement pass via Nano Banana (`image-generator`).
AutoLab's Rust Stage 8 then extracts the smooth OKLab delta (ΔL_low, Δa, Δb) and
applies it directly onto the full 50MP RAW export with 0% resolution loss.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path


def find_agy_binary() -> str:
    found = shutil.which("agy")
    if found:
        return found
    for candidate in ("/usr/local/bin/agy", os.path.expanduser("~/.local/bin/agy")):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError("`agy` CLI was not found on PATH.")


def build_autolab_neural_prompt(analysis: dict, user_prompt: str = "") -> str:
    ctx = analysis.get("scene_context") or {}
    genre = str(ctx.get("genre") or "editorial photography")
    lighting = str(ctx.get("lighting") or "natural light")
    mood = str(ctx.get("mood") or "cinematic")
    subject = str(ctx.get("primary_subject") or "the main subject")

    is_portrait = any(
        k in (genre + " " + subject).lower()
        for k in ("portrait", "woman", "person", "face", "couple", "street_portrait")
    )
    is_night = any(
        k in (genre + " " + lighting + " " + mood).lower()
        for k in ("night", "neon", "street_night", "low-light", "indoor", "tungsten", "bar", "izakaya")
    )

    parts = [
        "Act as a master Hollywood DI colorist and Huedini-grade semantic relighting & color-grading engine.",
        f"Scene context: {genre} | Subject: {subject} | Lighting: {lighting} | Target mood: {mood}.",
        "STRICT 1:1 PIXEL ALIGNMENT LOCK (NON-NEGOTIABLE):",
        "- Preserve the EXACT same aspect ratio, framing, crop, camera angle, geometry, faces, expressions, poses, hair, clothing shapes, buildings, foliage shapes, and text.",
        "- Do NOT add, remove, move, resize, crop, or reshape ANY object or person.",
        "- Every single edge must align 1-to-1 with the input image so a delta transfer back to 50MP RAW aligns with zero ghosting.",
        "SEMANTIC COLOR & LIGHTING POLISH (DANIEL'S EDITORIAL FILM AESTHETIC):",
        "- Elevate the photograph from 'good edit' to 'gallery-grade 9.5/10 cinema still' using semantic region-aware color harmony and local lighting polish.",
        "- Clean up any harsh or distracting color casts (muddy fluorescent/LED spill, sickly green/magenta shadow noise, washed-out flat gray skies, or blown harsh white clothing/highlights).",
        "- Build rich, cohesive cinematic separation: deep clean ink/emerald-neutral shadows, luminous atmospheric midtones, creamy warm filmic highlight roll-off, and believable bounce light between surfaces.",
    ]
    if is_portrait:
        parts.append(
            "- PORTRAIT SKIN PRIORITY: Make human skin tones extraordinarily luminous, warm golden-peach, and natural (Kodak Vision3 500T / Portra editorial fidelity) — zero muddy olive, grey, or magenta cast on the face/neck, while giving the background deeper, cleaner cinematic color separation so the subject pops effortlessly."
        )
    if is_night:
        parts.append(
            "- NIGHT / MIXED-LIGHT POLISH: Tame harsh blown-out white shirts, LED signs, or sodium/fluorescent spill into rich Wong Kar-wai / Kodak 500T tungsten-amber highlights and deep velvety cyan-emerald shadows with subtle warm halation around practical lights."
        )
    if not is_portrait and not is_night:
        parts.append(
            "- LANDSCAPE / TRAVEL CINEMA: Deepen foliage into rich dark emerald (never neon/yellow-green), give water/skies painterly depth and atmospheric glow, keep snow/clouds clean silver-ivory, and separate foreground from background with natural sculpted light."
        )
    if user_prompt and user_prompt.strip():
        parts.append(f"- ADDITIONAL DIRECTOR NOTE: {user_prompt.strip()}")
    return "\n".join(parts)


def run_neural_color_pass(
    base_jpg: Path,
    analysis: dict,
    out_path: Path,
    user_prompt: str = "",
    timeout_s: int = 180,
) -> Path:
    """Run Nano Banana via local `agy` CLI ($0 quota) and save the semantic guide image to `out_path`."""
    agy_bin = find_agy_binary()
    base_abs = str(base_jpg.resolve())
    prompt = build_autolab_neural_prompt(analysis, user_prompt=user_prompt)

    agy_instruction = (
        f"Invoke the image-generator subagent (Nano Banana) to perform a pixel-aligned semantic color & lighting polish "
        f"on the target photograph at {base_abs}, preserving its exact aspect ratio and 1:1 composition.\n\n"
        f"Pass these exact instructions to image-generator:\n{prompt}\n\n"
        f"Once image-generator returns the saved output image path, reply ONLY with that single absolute file path and nothing else."
    )

    env = os.environ.copy()
    env["PATH"] = f"/usr/local/bin:{os.path.expanduser('~/.local/bin')}:{env.get('PATH', '')}"

    proc = subprocess.run(
        [
            agy_bin,
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--effort",
            "low",
            f"-p={agy_instruction}",
        ],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=env,
    )

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"agy neural pass failed (rc={proc.returncode}): {combined[-400:]}")

    candidates = re.findall(r"(/[A-Za-z0-9._/\-]+\.(?:png|jpe?g|webp))", combined, flags=re.IGNORECASE)
    excluded = {os.path.abspath(base_abs)}
    src_out = None
    for cand in reversed(candidates):
        abs_c = os.path.abspath(cand)
        if abs_c not in excluded and os.path.isfile(abs_c):
            src_out = Path(abs_c)
            break

    if src_out is None:
        raise RuntimeError(f"Nano Banana did not return a readable image path. Output: {combined[-400:]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_out, out_path)
    return out_path
