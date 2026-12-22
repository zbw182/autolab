#!/usr/bin/env python3
"""End-to-end Zero-Prompt RAW Auto-Grader (AutoLab v6: Parallel 3-Variant Bracket + gemini-4-neon Judge).

Usage:
  auto_grade.py DSC00661.ARW -o ./out
  auto_grade.py DSC00661.ARW --style daniel_travel --full-res
  auto_grade.py DSC00661.ARW --mode linear --max-iters 3
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bracket_judge import judge_bracket, make_initial_bracket, make_multilook_tournament
from neural_recolor import run_neural_color_pass
from photo_analyzer import DEFAULT_MODEL, analyze_photo, extract_preview_and_exif
from photo_critiquer import apply_recipe_patches, critique_edit
from recipe_synthesizer import clamp_recipe, dump_yaml, load_base_look, synthesize_recipe


def render_with_yaml(
    photo_path: Path,
    yaml_path: Path,
    out_dir: Path,
    half_size: bool = True,
    max_edge: int | None = 1600,
    linear_cache: Path | None = None,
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
    if linear_cache is not None:
        cmd.extend(["--linear-cache", str(linear_cache)])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError(f"autolab process failed: {res.stderr.strip() or res.stdout.strip()}")

    stem = photo_path.stem
    # Match exact look name from yaml_path when possible so parallel renders never collide
    look_name = ""
    for line in yaml_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("name:"):
            look_name = line.split(":", 1)[1].strip().strip('"').strip("'")
            break
    if look_name:
        exact = out_dir / f"{stem}_{look_name}.jpg"
        if exact.exists():
            return exact
    candidates = sorted(out_dir.glob(f"{stem}_*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise RuntimeError(f"No output JPEG found in {out_dir}")
    return candidates[0]


def render_bracket_parallel(
    photo_path: Path,
    variants: dict[str, dict],
    out_dir: Path,
    prefix: str,
) -> list[tuple[str, Path, dict]]:
    """Render 3 bracket variants in parallel (half-size 1600px, ~10-12s total)."""
    stem = photo_path.stem

    cache_path = out_dir / f"{stem}_1600.lin"
    items = list(variants.items())

    def _one(item: tuple[str, dict]) -> tuple[str, Path, dict]:
        tag, rec = item
        rec_copy = json.loads(json.dumps(rec))
        rec_copy["name"] = f"{prefix}_{tag}"
        yp = out_dir / f"{stem}_{prefix}_{tag}.yaml"
        yp.write_text(dump_yaml(rec_copy) + "\n", encoding="utf-8")
        jpg = render_with_yaml(photo_path, yp, out_dir, half_size=True, max_edge=1600, linear_cache=cache_path)
        return tag, jpg, rec_copy

    # First render populates the 1600px linear cache once; all subsequent parallel renders read it in ~3ms!
    if not cache_path.exists() and items:
        first = _one(items[0])
        with ThreadPoolExecutor(max_workers=3) as ex:
            rest = list(ex.map(_one, items[1:]))
        return [first] + rest

    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(_one, items))
    return res


def run_bracket_v6(
    photo_path: Path,
    orig_png: bytes,
    analysis: dict,
    base_look: dict,
    initial_recipe: dict,
    out_dir: Path,
    model: str,
    target_score: float = 9.0,
    max_rounds: int = 4,
    rec_look_name: str = "daniel_travel",
    pin_style: bool = False,
) -> tuple[dict, Path, float, list[dict]]:
    """AutoLab v7.2: Zero-Reference Multi-Look Round-1 Tournament + Iterative Surgical Rounds until >= 9.0/10."""
    rounds_log: list[dict] = []

    # Round 1: Multi-Look Tournament (3 genuinely distinct base looks side-by-side) unless user pinned --style
    if pin_style:
        r1_recipes = make_initial_bracket(initial_recipe, base_look, analysis=analysis)
        r1_base_looks = {"A": base_look, "B": base_look, "C": base_look}
        r1_look_names = {"A": rec_look_name, "B": f"{rec_look_name}+B", "C": f"{rec_look_name}+C"}
    else:
        r1_recipes, r1_base_looks, r1_look_names = make_multilook_tournament(
            initial_recipe, base_look, rec_look_name, analysis, load_base_look
        )

    t_r1 = time.time()
    r1_rendered = render_bracket_parallel(photo_path, r1_recipes, out_dir, "r1")
    r1_render_s = round(time.time() - t_r1, 2)

    t_j1 = time.time()
    r1_judge = judge_bracket(
        ref_bytes=orig_png,
        ref_label="SOOC",
        variants=[(tag, jpg.read_bytes(), rec) for tag, jpg, rec in r1_rendered],
        analysis=analysis,
        round_num=1,
        model=model,
        max_rounds=max_rounds,
        target_score=target_score,
        tile_labels=r1_look_names,
    )
    r1_judge_s = round(time.time() - t_j1, 2)

    r1_map = {tag: (jpg, rec) for tag, jpg, rec in r1_rendered}
    win1_tag = str(r1_judge.get("winner") or "A").upper()
    if win1_tag not in r1_map:
        win1_tag = "A"
    best_jpg, best_recipe = r1_map[win1_tag]
    active_base_look = r1_base_looks[win1_tag]
    win1_look = r1_look_names[win1_tag]
    best_score = float(r1_judge.get("winner_score", 7.0))
    passed = best_score >= target_score
    flaws1 = r1_judge.get("remaining_flaws") or []

    tourn_str = " | ".join(f"{t}:{r1_look_names[t]}" for t in ("A", "B", "C"))
    print(
        f"      Round 1 Tournament [{tourn_str}]: winner={win1_tag} ({win1_look}) score={best_score:.2f}/10 "
        f"[render={r1_render_s}s, judge={r1_judge_s}s]",
        flush=True,
    )
    print(f"        Verdict: {r1_judge.get('verdict', '')}", flush=True)
    if flaws1:
        print(f"        Flaws:   {'; '.join(flaws1[:3])}", flush=True)

    rounds_log.append({
        "round": 1,
        "tournament_looks": r1_look_names,
        "winner": win1_tag,
        "winning_look": win1_look,
        "winner_score": best_score,
        "pass": passed,
        "render_seconds": r1_render_s,
        "judge_seconds": r1_judge_s,
        "verdict": r1_judge.get("verdict"),
        "remaining_flaws": flaws1,
    })

    if passed:
        print(f"      Passed {target_score:.1f}+ editorial threshold in Round 1!", flush=True)
        return best_recipe, best_jpg, best_score, rounds_log

    prev_judge = r1_judge
    prev_win_tag = f"R1_{win1_tag}_{win1_look}"

    for rnum in range(2, max_rounds + 1):
        raw_next = prev_judge.get("next_variants") or {}
        rn_recipes: dict[str, dict] = {}
        any_patch = False
        for tag, pkey in (("A", "R1"), ("B", "R2"), ("C", "R3")):
            patches = raw_next.get(pkey) or raw_next.get(tag) or {}
            if isinstance(patches, dict) and patches:
                any_patch = True
                rn_recipes[tag] = clamp_recipe(apply_recipe_patches(best_recipe, patches), active_base_look)
            else:
                rn_recipes[tag] = json.loads(json.dumps(best_recipe))
        if not any_patch:
            print(f"      Stopping before Round {rnum}: judge returned no further patch proposals.", flush=True)
            break

        t_rn = time.time()
        rn_rendered = render_bracket_parallel(photo_path, rn_recipes, out_dir, f"r{rnum}")
        rn_render_s = round(time.time() - t_rn, 2)

        t_jn = time.time()
        rn_judge = judge_bracket(
            ref_bytes=best_jpg.read_bytes(),
            ref_label=f"{prev_win_tag} ({best_score:.1f})",
            variants=[(tag, jpg.read_bytes(), rec) for tag, jpg, rec in rn_rendered],
            analysis=analysis,
            round_num=rnum,
            model=model,
            max_rounds=max_rounds,
            target_score=target_score,
        )
        rn_judge_s = round(time.time() - t_jn, 2)

        rn_map = {tag: (jpg, rec) for tag, jpg, rec in rn_rendered}
        win_tag = str(rn_judge.get("winner") or "REF").upper()
        win_score = float(rn_judge.get("winner_score", best_score))
        if win_tag in rn_map:
            best_jpg, best_recipe = rn_map[win_tag]
            best_score = max(best_score, win_score)
            prev_win_tag = f"R{rnum}_{win_tag}"
        else:
            win_tag = "REF"

        passed = best_score >= target_score
        flaws_n = rn_judge.get("remaining_flaws") or []
        print(
            f"      Round {rnum} Surgical [A|B|C vs {prev_win_tag}]: winner={win_tag} score={best_score:.2f}/10 "
            f"[render={rn_render_s}s, judge={rn_judge_s}s]",
            flush=True,
        )
        print(f"        Verdict: {rn_judge.get('verdict', '')}", flush=True)
        if flaws_n:
            print(f"        Flaws:   {'; '.join(flaws_n[:3])}", flush=True)

        rounds_log.append({
            "round": rnum,
            "winner": win_tag,
            "winner_score": best_score,
            "pass": passed,
            "render_seconds": rn_render_s,
            "judge_seconds": rn_judge_s,
            "verdict": rn_judge.get("verdict"),
            "remaining_flaws": flaws_n,
        })
        prev_judge = rn_judge

        if passed:
            print(f"      Passed {target_score:.1f}+ editorial threshold in Round {rnum}!", flush=True)
            break

    return best_recipe, best_jpg, best_score, rounds_log


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-prompt end-to-end pro RAW auto-grader (AutoLab v6).")
    parser.add_argument("photo", type=Path, help="Path to RAW (.ARW, etc.) or image file")
    parser.add_argument("-o", "--out-dir", type=Path, default=Path("./auto_grade_out"))
    parser.add_argument("--style", default=None, help="Optional base look override (e.g. daniel_travel, daniel_golden_hour, kohki)")
    parser.add_argument("--mode", choices=["bracket", "linear"], default="bracket", help="Grading loop mode (default: bracket v6)")
    parser.add_argument("--max-iters", type=int, default=3, help="Max iterations for --mode linear (default: 3)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL})")
    parser.add_argument("--full-res", action="store_true", help="Render final winning recipe at full sensor resolution")
    parser.add_argument("--neural-color", action="store_true", help="AutoLab v10.0: Run Nano Banana semantic color/lighting pass + 50MP OKLab detail-locked transfer")
    parser.add_argument("--neural-strength", type=float, default=0.78, help="Semantic OKLab chroma strength (0.0-1.0, default: 0.78)")
    parser.add_argument("--neural-luma", type=float, default=0.62, help="Low-frequency lighting/contrast delta strength (0.0-1.0, default: 0.62)")
    parser.add_argument("--neural-prompt", default="", help="Optional extra creative direction for the Nano Banana pass")
    args = parser.parse_args()

    if not args.photo.exists():
        print(f"Error: file not found: {args.photo}", file=sys.stderr)
        sys.exit(1)

    t_start = time.time()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.photo.stem

    print(f"[1/4] Analyzing {args.photo.name} ({args.model} + EXIF + linear RAW telemetry)...", flush=True)
    orig_png, _ = extract_preview_and_exif(args.photo, max_width=1024)
    analysis = analyze_photo(args.photo, model=args.model)
    (out_dir / f"{stem}.analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")

    rec_look = args.style or (analysis.get("creative_direction") or {}).get("recommended_base_look") or "daniel_travel"
    base_look = load_base_look(rec_look)
    print(
        f"      Genre={analysis.get('scene_context', {}).get('genre')} | "
        f"InitialLook={rec_look} | Mood={analysis.get('scene_context', {}).get('mood')}",
        flush=True,
    )

    print(f"[2/4] Synthesizing initial recipe ({args.model})...", flush=True)
    recipe = synthesize_recipe(analysis, style_override=args.style, model=args.model)

    if args.mode == "bracket":
        print(f"[3/4] Running AutoLab v7.2 Multi-Look Tournament + {args.model} Pairwise Judge...", flush=True)
        best_recipe, best_jpg, best_score, iterations_log = run_bracket_v6(
            args.photo,
            orig_png,
            analysis,
            base_look,
            recipe,
            out_dir,
            args.model,
            rec_look_name=rec_look,
            pin_style=bool(args.style),
        )
        best_iter = len(iterations_log)
    else:
        iterations_log = []
        history_notes: list[str] = []
        best_score = -1.0
        best_iter = 1
        best_recipe = recipe
        best_jpg = None

        print(f"[3/4] Running linear critique & refinement loop (up to {args.max_iters} iters)...", flush=True)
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
            print(f"      Iter {it}: score={score:.2f}/10 ({'PASS' if passed else 'REFINE'}) [render={render_s}s, critique={crit_s}s]", flush=True)
            iterations_log.append({"iteration": it, "overall_score": score, "pass": passed, "critical_flaws": flaws, "refinement_plan": plan})
            history_notes.append(f"Iter {it} scored {score:.2f}/10. Flaws: {'; '.join(flaws[:2])}. Plan: {plan}")
            if score > best_score:
                best_score = score
                best_iter = it
                best_recipe = json.loads(json.dumps(recipe))
                best_jpg = rendered_jpg
            if passed:
                break
            if it < args.max_iters:
                recipe = critique.get("refined_recipe") or recipe

    # Save pure v9.1 winning preview before neural pass so we can always compare v9.1 vs v10.0!
    v9_preview_jpg = out_dir / f"{stem}_v9_base.jpg"
    if best_jpg and best_jpg.exists():
        shutil.copy2(best_jpg, v9_preview_jpg)

    neural_meta = None
    if args.neural_color and v9_preview_jpg.exists():
        t_n = time.time()
        print(
            f"[3.5/4] Running AutoLab v10.0 Nano Banana semantic color pass "
            f"(strength={args.neural_strength:.2f}, luma={args.neural_luma:.2f})...",
            flush=True,
        )
        neural_guide_path = out_dir / f"{stem}_neural_guide.png"
        try:
            run_neural_color_pass(
                base_jpg=v9_preview_jpg,
                analysis=analysis,
                out_path=neural_guide_path,
                user_prompt=args.neural_prompt,
            )
            best_recipe["neural"] = {
                "base_path": str(v9_preview_jpg.resolve()),
                "guide_path": str(neural_guide_path.resolve()),
                "strength": round(float(args.neural_strength), 3),
                "luma_strength": round(float(args.neural_luma), 3),
            }
            neural_s = round(time.time() - t_n, 2)
            print(f"        Nano Banana guide ready in {neural_s}s -> {neural_guide_path.name}", flush=True)
            neural_meta = {
                "enabled": True,
                "seconds": neural_s,
                "base_path": str(v9_preview_jpg),
                "guide_path": str(neural_guide_path),
                "strength": args.neural_strength,
                "luma_strength": args.neural_luma,
            }
        except Exception as exc:
            print(f"        WARNING: Neural pass failed ({exc}); falling back cleanly to v9.1 edit.", flush=True)
            neural_meta = {"enabled": False, "error": str(exc)}

    final_yaml = out_dir / f"{stem}_final.yaml"
    best_recipe["name"] = "final"
    final_yaml.write_text(dump_yaml(best_recipe) + "\n", encoding="utf-8")

    final_jpg = out_dir / f"{stem}_final.jpg"
    if args.full_res:
        print(f"[4/4] Exporting full-resolution winning edit (score {best_score:.2f}/10)...", flush=True)
        rendered_full = render_with_yaml(args.photo, final_yaml, out_dir, half_size=False, max_edge=None)
        if rendered_full != final_jpg:
            shutil.copy2(rendered_full, final_jpg)
    elif best_jpg:
        if args.neural_color and neural_meta and neural_meta.get("enabled"):
            print(f"[4/4] Rendering detail-locked v10.0 preview (score {best_score:.2f}/10)...", flush=True)
            rendered_prev = render_with_yaml(args.photo, final_yaml, out_dir, half_size=True, max_edge=1600)
            if rendered_prev != final_jpg:
                shutil.copy2(rendered_prev, final_jpg)
        else:
            print(f"[4/4] Finalizing winning edit (score {best_score:.2f}/10) -> {final_jpg.name}", flush=True)
            shutil.copy2(best_jpg, final_jpg)

    report = {
        "source": str(args.photo.resolve()),
        "mode": args.mode,
        "model": args.model,
        "total_seconds": round(time.time() - t_start, 2),
        "best_iteration": best_iter,
        "best_score": best_score,
        "neural": neural_meta,
        "final_yaml": str(final_yaml),
        "final_image": str(final_jpg),
        "iterations": iterations_log,
    }
    (out_dir / f"{stem}_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {report['total_seconds']}s! Winning edit: {final_jpg} ({best_score:.2f}/10)", flush=True)


if __name__ == "__main__":
    main()
