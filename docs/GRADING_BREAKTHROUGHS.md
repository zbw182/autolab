# AutoLab Grading Breakthroughs (Kohki v3 Milestone)

This document locks in the Rust darkroom upgrades and AI auto-grading pipeline changes that moved `autolab` from flat/muddy ~6.0/10 renders to consistent 8.4–9.0/10 film-editorial results on Sony `.ARW` RAWs.

## 1. Rust Darkroom Pipeline Upgrades (`src/pipeline.rs`, `src/config.rs`)

- **AgX White-Point Anchor (`0.84 -> 0.94` + white-point scale):** Fixed the #1 visual defect ("gray clouds / muddy highlights") where AgX compressed crisp white highlights (`p95 ~ 0.99` SOOC) down to dull ~0.78–0.87 gray.
- **Sony 3x3 Matrix Skin-Hue Correction (`-3.5°` OKLCh):** Compensated for `rawler`'s simple 3x3 calibration matrix shifting Sony skin tones `+3°` toward yellow-olive, restoring natural rosy/porcelain skin tones when `skin_protect > 0.3`.
- **Linear Highlight Recovery (`tone.highlights`) & Improved Shadow Lift (`tone.shadow_lift`):** Smooth linear-light masks before AgX so blown skies/rim lights recover cleanly and deep shadows lift without turning washed out.
- **Atmospheric Dehaze (`tone.dehaze`):** Dark-channel veiling-glare estimation (`airlight = 0.94`) to cut haze/fog and restore contrast depth in mist, backlit scenes, and rainy streets.
- **Luminance-Aware Local Masking (`local.*`):**
  - **Sky Gradient (`sky_ev`, `sky_temp`, `sky_end_y`):** Pulls down bright skies and shifts sky temperature independently of the foreground.
  - **Radial Subject Spotlight (`subject_cx`, `subject_cy`, `subject_radius`, `subject_ev`, `subject_warmth`):** Targeted editorial key-light dodge on the subject's face/torso without overexposing the background.

## 2. Full Kohki Yamaguchi Preset Library (`looks/*.yaml`)

Imported the complete Kohki Yamaguchi Signature Preset Pack from `.xmp` with full per-channel RGB & Master tone curves:
- `kohki` (KS Classic I — primary default), `ks_classic_2`, `ks_classic_3`
- `ks_mod_1`, `ks_mod_2`
- `balmy`, `balmy_2` (warm filmic)
- `brisker`, `brisker_2` (cool moody / rainy street)

## 3. Zero-Prompt AI Auto-Grade Loop (`tools/`)

- **Pipeline:** `photo_analyzer.py` (EXIF + linear RAW telemetry + vision) → `recipe_synthesizer.py` (YAML recipe generation) → `autolab process` → `photo_critiquer.py` (7-dimension editorial rubric) → iterative refinement (up to 3 passes, auto-selects highest-scoring iteration).
- **What made the Kohki v3 loop click:**
  - Anchoring creative direction around the **Kohki Yamaguchi family** as the primary aesthetic baseline instead of timid generic adjustments.
  - Preserving full per-channel RGB/Master tone curves during YAML synthesis/round-trip.
  - Giving the critiquer explicit authority to demand **bolder contrast, accurate radial subject mask placement (`cx/cy`), sky gradient pulls, and skin-tone cleanup**.

## 4. Verified Benchmark Results (Asia Trip RAWs, Zero-Prompt)

| Shot | Base Look | Score Trajectory | Winning Iter |
| --- | --- | --- | --- |
| Izakaya Night Portrait (`DSC09452`) | `kohki` | `8.10 -> 8.96/10` (PASS) | Iter 2 |
| Kyoto Street (`DSC00181`) | `kohki` | `7.57 -> 8.77/10` (PASS) | Iter 3 |
| Kyoto Kimono & Parasol (`DSC09882`) | `kohki` | `7.11 -> 8.53/10` | Iter 3 |
| Michelle Ha Long (`DSC01109`) | `kohki` | `7.24 -> 8.57/10` | Iter 2 |
| Ha Long Bay Kayak (`DSC01162`) | `kohki` | `6.90 -> 8.44/10` | Iter 3 |
| Rainy Street Umbrellas (`DSC09237`) | `brisker` | `6.36 -> 8.24/10` | Iter 3 |

## 5. Operational Best Practice (Agent Media Budget)

When batch-curating or reviewing NAS RAWs via an AI agent:
- Stitch candidate thumbnails into a **single contact sheet** (`rawcat --stdout-png -w 420`) and delegate visual inspection to a short-lived subagent rather than loading dozens of individual photos into the main conversation.
