# Daniel's AutoLab Taste Rules (Living Feedback Log)

## Approved Hero Aesthetics (Seeded from 13 Asia Trip Winners)
- **Primary Look:** Kohki Yamaguchi editorial film (`kohki`, `ks_classic_2`, `brisker`) — bold tonal depth, clean color separation, poetic atmosphere, never timid or SOOC-like.
- **Portraits:** Luminous, natural warm/porcelain skin (never sunburned orange); strong subject separation via targeted `local.subject_ev` without crushing dark clothes into featureless blobs.
- **Overcast / Mist / Street:** Rich tonal separation and tactile depth (wet cobblestones, emerald water/foliage, deep shadows with crisp highlight anchors).

## Explicit Rejections & Quantitative Guardrails
- **NEVER allow a flat, milky shadow floor (`#08 DSC09053` feedback: "too flat"):**
  - If post-render scope `p02 > 0.082` (or `p10 - p02 < 0.025`), shadows are washed into a flat gray slab.
  - Fix: raise `tone.black_point` (`0.015..0.032`), lower `tone.matte_lift` (`0.0..0.008`), rein in excessive `tone.shadow_lift`, and boost `tone.contrast` / `tone.micro_contrast` / `tone.dehaze`.
- **NEVER stack warm saturation onto sunburned skin:** keep `color.hsl.orange.sat_scale` in `0.86..0.96` and `orange.lum_shift` in `+0.04..+0.12`.
- **NEVER drop or flatten `curves` or `calibration`** from the Kohki base look.
