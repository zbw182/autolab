#!/usr/bin/env python3
"""End-to-end Zero-Prompt RAW Auto-Grader (Analyze -> Synthesize -> Render -> Critique -> Refine).

Usage:
  auto_grade.py DSC08723.ARW -o ./out --max-iters 3
  auto_grade.py DSC08723.ARW --style halsbana --full-res
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from photo_analyzer import DEFAULT_MODEL, analyze_photo, extract_preview_and_exif
from photo_critiquer import critique_edit
from recipe_synthesizer import dump_yaml, load_base_look, synthesize_recipe


def render_with_yaml(
    photo_path: Path,
    yaml_path: Path,
    out_dir: Path,
    half_size: bool = True,
    max_edge: int | None = 1600,
) -> Path:
    cmd = [
        "autolab",
        "process",
        str(photo_path),
        "-l",
        str(yaml_path),
        "-o",
        str(out_dir),
    ]
    if half_size:
        cmd.append("--half-size")
    if max_edge:
        cmd.extend(["--max-edge", str(max_edge)])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"autolab process failed: {res.stderr.strip() or res.stdout.strip()}")

    # Find the generated output jpg matching stem + look name
    stem = photo_path.stem
    candidates = sorted(out_dir.glob(f"{stem}_*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise RuntimeError(f"No output JPEG found in {out_dir}")
    return candidates[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-prompt end-to-end pro RAW auto-grader.")
    parser.add_argument("photo", type=Path, help="Path to RAW (.ARW, etc.) or image file")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("./auto_grade_out"))
    parser.add_argument("--style", default=None, help="Optional base look override (e.g. halsbana, kohki, mighty)")
    parser.add_argument("--max-iters", type=int, default=3, help="Max critique/refinement iterations (default: 3)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL})")
    parser.add_argument("--full-res", action="store_true", help="Render final winning recipe at full sensor resolution")
    args = parser.parse_args()

    if not args.photo.exists():
        print(f"Error: file not found: {args.photo}", file=sys.stderr)
        sys.exit(1)

    t_start = time.time()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.photo.stem

    print(f"[1/4] Analyzing {args.photo.name} (EXIF + linear RAW telemetry + vision)...", flush=True)
    orig_png, _ = extract_preview_and_exif(args.photo, max_width=1024)
    analysis = analyze_photo(args.photo, model=args.model)
    (out_dir / f"{stem}.analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    rec_look = args.style or (analysis.get("creative_direction") or {}).get("recommended_base_look") or "neutral_film"
    base_look = load_base_look(rec_look)
    print(
        f"      Genre={analysis.get('scene_context', {}).get('genre')} | "
        f"BaseLook={rec_look} | Mood={analysis.get('scene_context', {}).get('mood')}",
        flush=True,
    )

    print(f"[2/4] Synthesizing initial recipe (iter 1)...", flush=True)
    recipe = synthesize_recipe(analysis, style_override=args.style, model=args.model)

    iterations_log = []
    history_notes: list[str] = []
    best_score = -1.0
    best_iter = 1
    best_recipe = recipe
    best_jpg: Path | None = None

    print(f"[3/4] Running pro creative critique & refinement loop (up to {args.max_iters} iters)...", flush=True)
    for it in range(1, max(1, args.max_iters) + 1):
        recipe["name"] = f"auto_iter{it}"
        yaml_path = out_dir / f"{stem}_iter{it}.yaml"
        yaml_path.write_text(dump_yaml(recipe) + "\n", encoding="utf-8")

        t_r = time.time()
        rendered_jpg = render_with_yaml(args.photo, yaml_path, out_dir, half_size=True, max_edge=1600)
        render_s = round(time.time() - t_r, 2)

        t_c = time.time()
        critique = critique_edit(
            orig_png_bytes=orig_png,
            edit_jpg_bytes=rendered_jpg.read_bytes(),
            current_recipe=recipe,
            base_look=base_look,
            analysis=analysis,
            iteration=it,
            history_notes=history_notes,
            best_jpg_bytes=best_jpg.read_bytes() if best_jpg else None,
            best_score=best_score if best_jpg else None,
            best_recipe=best_recipe if best_jpg else None,
            model=args.model,
        )
        crit_s = round(time.time() - t_c, 2)

        score = float(critique.get("overall_score", 0.0))
        passed = bool(critique.get("pass", False))
        flaws = critique.get("critical_flaws") or []
        plan = critique.get("refinement_plan") or ""
        scores_compact = " | ".join(
            f"{k[:4]}={v.get('score')}"
            for k, v in (critique.get("scores") or {}).items()
            if isinstance(v, dict)
        )
        print(
            f"      Iter {it}: score={score:.2f}/10 ({'PASS' if passed else 'REFINE'}) "
            f"[render={render_s}s, critique={crit_s}s] :: {scores_compact}",
            flush=True,
        )
        if flaws:
            print(f"        Flaws: {'; '.join(flaws[:3])}", flush=True)
        if plan and not passed and it < args.max_iters:
            print(f"        Move:  {plan}", flush=True)

        iterations_log.append(
            {
                "iteration": it,
                "yaml": str(yaml_path),
                "image": str(rendered_jpg),
                "render_seconds": render_s,
                "critique_seconds": crit_s,
                "overall_score": score,
                "pass": passed,
                "scores": critique.get("scores"),
                "what_works": critique.get("what_works"),
                "critical_flaws": flaws,
                "refinement_plan": plan,
            }
        )
        history_notes.append(f"Iter {it} scored {score:.2f}/10. Flaws: {'; '.join(flaws[:2])}. Plan: {plan}")

        if score > best_score:
            best_score = score
            best_iter = it
            best_recipe = json.loads(json.dumps(recipe))
            best_jpg = rendered_jpg

        if passed:
            print(f"      Passed editorial threshold on iter {it}!", flush=True)
            break

        if it < args.max_iters:
            recipe = critique.get("refined_recipe") or recipe

    # Save winning YAML & final export
    final_yaml = out_dir / f"{stem}_final.yaml"
    best_recipe["name"] = "final"
    final_yaml.write_text(dump_yaml(best_recipe) + "\n", encoding="utf-8")

    final_jpg = out_dir / f"{stem}_final.jpg"
    if args.full_res:
        print(f"[4/4] Exporting full-resolution winning edit (from iter {best_iter}, score {best_score:.2f}/10)...", flush=True)
        rendered_full = render_with_yaml(args.photo, final_yaml, out_dir, half_size=False, max_edge=None)
        if rendered_full != final_jpg:
            shutil.copy2(rendered_full, final_jpg)
    elif best_jpg:
        print(f"[4/4] Finalizing winning edit (iter {best_iter}, score {best_score:.2f}/10) -> {final_jpg.name}", flush=True)
        shutil.copy2(best_jpg, final_jpg)

    report = {
        "source": str(args.photo.resolve()),
        "total_seconds": round(time.time() - t_start, 2),
        "best_iteration": best_iter,
        "best_score": best_score,
        "final_yaml": str(final_yaml),
        "final_image": str(final_jpg),
        "iterations": iterations_log,
    }
    report_path = out_dir / f"{stem}_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {report['total_seconds']}s! Winning edit: {final_jpg} (iter {best_iter}, {best_score:.2f}/10)", flush=True)


if __name__ == "__main__":
    main()
