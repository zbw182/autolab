//! Rayon-parallel scene-referred RAW-to-final-edit processing pipeline:
//! Linear EV + Bradford CAT -> Gamut Compression -> Linear Halation/Bloom ->
//! AgX View Transform -> OKLab/OKLCh Perceptual Grading -> Optical Finish.

use crate::analyzer::{analyze_scene, SceneAnalysis};
use crate::color_science::{
    agx_tonemap, artist_hue_to_oklch, build_bradford_wb_matrix, build_calibration_matrix,
    build_curve_lut, eval_lut, gamut_compress_linear, linear_srgb_to_oklab, mat3_mul, mat3_mul_vec,
    oklab_to_linear_srgb, oklab_to_oklch, oklch_hue_weight, oklch_to_oklab,
};
use crate::config::{HSLBand, LookProfile};
use crate::image_buf::{
    gaussian_blur_plane, linear_to_srgb_scalar, srgb_to_linear_scalar, RgbBuffer,
};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;

pub struct PipelineResult {
    pub srgb: RgbBuffer,
    pub analysis: SceneAnalysis,
}

pub fn process_image(linear: &RgbBuffer, look: &LookProfile, seed: u64) -> PipelineResult {
    let analysis = analyze_scene(linear, &look.auto_exposure, &look.white_balance);
    let w = linear.width;
    let h = linear.height;

    // ========================================================================
    // Stage 1: Linear Exposure + Bradford Chromatic Adaptation + Gamut Compress
    // ========================================================================
    let ev_mult = 2.0f32.powf(analysis.recommended_ev);
    let wb_mat = build_bradford_wb_matrix(
        analysis.wb_gains,
        look.white_balance.temp_shift,
        look.white_balance.tint_shift,
    );
    let cal_mat = build_calibration_matrix(
        look.calibration.red_hue,
        look.calibration.red_sat,
        look.calibration.green_hue,
        look.calibration.green_sat,
        look.calibration.blue_hue,
        look.calibration.blue_sat,
    );
    let combined_mat = mat3_mul(&cal_mat, &wb_mat);

    let mut work = linear.clone();
    work.data.par_chunks_exact_mut(3).for_each(|px| {
        // Highlight reconstruction: smoothly desaturate near-clipped RAW channels toward
        // luminance-preserving neutral white (strictly monotonic, zero banding rings or magenta skies).
        let max_raw = px[0].max(px[1]).max(px[2]);
        let mut r = px[0];
        let mut g = px[1];
        let mut b = px[2];
        if max_raw > 0.72 {
            let t = ((max_raw - 0.72) / 0.26).clamp(0.0, 1.0);
            let blend = t * t * (3.0 - 2.0 * t);
            let neutral = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            r = r * (1.0 - blend) + neutral * blend;
            g = g * (1.0 - blend) + neutral * blend;
            b = b * (1.0 - blend) + neutral * blend;
        }
        let scaled = [r * ev_mult, g * ev_mult, b * ev_mult];
        let adapted = mat3_mul_vec(&combined_mat, scaled);
        let safe = gamut_compress_linear(adapted);
        px[0] = safe[0];
        px[1] = safe[1];
        px[2] = safe[2];
    });

    // ========================================================================
    // Stage 2: Linear-Space Halation & Specular Bloom (before tone mapping!)
    // ========================================================================
    let hal_s = look.optics.halation_strength;
    let bloom_s = look.optics.bloom_strength;
    if hal_s > 0.001 || bloom_s > 0.001 {
        let scale = (w.max(h) as f32) / 2048.0;
        let thresh = look.optics.halation_threshold;
        let n = work.num_pixels();
        let mut hl_r = vec![0.0f32; n];
        let mut hl_g = vec![0.0f32; n];
        let mut hl_b = vec![0.0f32; n];

        hl_r.par_iter_mut()
            .zip(hl_g.par_iter_mut())
            .zip(hl_b.par_iter_mut())
            .zip(work.data.par_chunks_exact(3))
            .for_each(|(((hr, hg), hb), px)| {
                let luma = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
                let raw_luma_ex = (luma - thresh).max(0.0);
                // Kodak Vision3 physical halation (v8.7): red-sensitive bottom emulsion reflects warm tungsten/amber
                // lanterns & neon emitters (px[0] >> px[2]) even at modest twilight luminance (zero cool cloud/snow bloom!)
                let warmth = ((px[0] - px[2]) / (px[0] + 1e-4)).clamp(0.0, 1.0);
                let warm_ex = if warmth > 0.40 {
                    (px[0] - thresh * 0.36).max(0.0) * ((warmth - 0.40) / 0.60) * 1.15
                } else {
                    0.0
                };
                let raw_excess = raw_luma_ex.max(warm_ex);
                if raw_excess > 0.0 {
                    // Soft-cap extreme specular energy (headlights/bare bulbs) so bloom glows instead of blowing flat
                    let excess = raw_excess / (1.0 + raw_excess * 0.85);
                    let denom = luma.max(px[0] * 0.5).max(1e-5);
                    let k = excess / denom;
                    *hr = px[0] * k;
                    *hg = px[1] * k;
                    *hb = px[2] * k;
                }
            });

        if hal_s > 0.001 {
            let sigma = (look.optics.halation_radius * scale).max(1.0);
            let br = gaussian_blur_plane(&hl_r, w, h, sigma);
            let bg = gaussian_blur_plane(&hl_g, w, h, (sigma * 0.65).max(0.8));
            let bb = gaussian_blur_plane(&hl_b, w, h, (sigma * 0.35).max(0.5));
            let factor = hal_s * 0.80;
            work.data
                .par_chunks_exact_mut(3)
                .enumerate()
                .for_each(|(i, px)| {
                    px[0] += br[i] * factor;
                    px[1] += bg[i] * (0.30 * factor);
                    px[2] += bb[i] * (0.06 * factor);
                });
        }

        if bloom_s > 0.001 {
            let sigma_b = (look.optics.bloom_radius * scale).max(2.0);
            let br = gaussian_blur_plane(&hl_r, w, h, sigma_b);
            let bg = gaussian_blur_plane(&hl_g, w, h, sigma_b);
            let bb = gaussian_blur_plane(&hl_b, w, h, sigma_b);
            let factor = bloom_s * 0.50;
            work.data
                .par_chunks_exact_mut(3)
                .enumerate()
                .for_each(|(i, px)| {
                    px[0] += br[i] * factor;
                    px[1] += bg[i] * factor;
                    px[2] += bb[i] * factor;
                });
        }
    }

    // ========================================================================
    // Stage 3: Linear Shadow/Highlight Recovery + Troy Sobotka's AgX View Transform
    // ========================================================================
    let sh_lift = look.tone.shadow_lift;
    let hl_adj = look.tone.highlights;
    if sh_lift.abs() > 1e-4 || hl_adj.abs() > 1e-4 {
        work.data.par_chunks_exact_mut(3).for_each(|px| {
            let luma = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).max(1e-6);
            let mut ev_delta = 0.0f32;
            if sh_lift.abs() > 1e-4 {
                // Smooth shadow mask peaking in deep shadows (luma < 0.18)
                let sw = (-luma / 0.16).exp();
                ev_delta += sh_lift * 1.65 * sw;
            }
            if hl_adj.abs() > 1e-4 {
                // Strictly monotonic C1-smooth highlight mask (never reverses slope -> zero halo/contour rings!)
                let hw = ((luma - 0.18) / (luma + 0.55)).clamp(0.0, 1.0);
                ev_delta += hl_adj * 1.10 * hw;
            }
            let gain = 2.0f32.powf(ev_delta);
            px[0] *= gain;
            px[1] *= gain;
            px[2] *= gain;
        });
    }

    // Stage 3b: Luminance-Aware Local Masking (Sky Gradient + Radial Subject Dodge + Foreground Burn + Monotonic Background Burn)
    let lm = &look.local;
    if lm.sky_ev.abs() > 1e-4
        || lm.sky_temp.abs() > 1e-4
        || lm.subject_ev.abs() > 1e-4
        || lm.subject_warmth.abs() > 1e-4
        || lm.fg_ev.abs() > 1e-4
        || lm.bg_ev.abs() > 1e-4
    {
        let sky_end = lm.sky_end_y.clamp(0.15, 0.70);
        let fg_start = lm.fg_start_y.clamp(0.45, 0.90);
        let rad = lm.subject_radius.clamp(0.10, 0.65);
        let inv_r2 = 1.0 / (rad * rad);
        let wf = w.max(1) as f32;
        let hf = h.max(1) as f32;

        // Precompute heavily blurred spatial luminance map when bg_ev is active so background dimming
        // acts smoothly on entire bokeh/background regions with ZERO per-pixel solarization or edge rings!
        let bg_smooth_luma: Option<Vec<f32>> = if lm.bg_ev < -1e-4 {
            let log_luma: Vec<f32> = work
                .data
                .chunks_exact(3)
                .map(|px| {
                    let y = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).max(0.0);
                    (y / (y + 0.35)).clamp(0.0, 1.0)
                })
                .collect();
            let sigma_bg = ((w.max(h) as f32) * 0.075).max(16.0);
            Some(gaussian_blur_plane(&log_luma, w, h, sigma_bg))
        } else {
            None
        };

        work.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, px)| {
                let x = (i % w) as f32 / wf;
                let y = (i / w) as f32 / hf;
                let luma = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).max(1e-6);

                // 1. Luminance-aware sky mask (only affects bright sky pixels near top, protects dark cliffs/mountain rock/trees/heads)
                if (lm.sky_ev.abs() > 1e-4 || lm.sky_temp.abs() > 1e-4) && y < sky_end * 1.35 {
                    let y_w = (1.0 - y / sky_end).clamp(0.0, 1.0);
                    let y_smooth = y_w * y_w * (3.0 - 2.0 * y_w);
                    let lum_w = ((luma - 0.20) / 0.28).clamp(0.0, 1.0);
                    let m = y_smooth * lum_w;
                    if m > 1e-4 {
                        let g = 2.0f32.powf(lm.sky_ev * m);
                        px[0] *= g * (1.0 + 0.18 * lm.sky_temp * m);
                        px[1] *= g;
                        px[2] *= g * (1.0 - 0.22 * lm.sky_temp * m);
                    }
                }

                // 2. Smooth radial subject spotlight (vertically elongated ellipse on portrait frames so face + neck +
                //    shoulders lift cohesively; warm-affinity weighting on subject_warmth so lanterns/canoes glow golden
                //    without yellowing cool grey roofs or snow!)
                if lm.subject_ev.abs() > 1e-4 || lm.subject_warmth.abs() > 1e-4 {
                    let y_aspect = if h > w { 0.72 } else { 1.0 };
                    let dx = (x - lm.subject_cx) * 1.15;
                    let dy = (y - lm.subject_cy) * y_aspect;
                    let d2 = (dx * dx + dy * dy) * inv_r2;
                    if d2 < 18.0 {
                        let m = (-0.5 * d2).exp();
                        let eff_ev = if lm.subject_ev > 0.0 {
                            let hl_guard = 1.0 - ((luma - 0.32) / 0.55).clamp(0.0, 0.85);
                            lm.subject_ev * hl_guard
                        } else {
                            lm.subject_ev
                        };
                        let g = 2.0f32.powf(eff_ev * m);
                        let warm_m = if lm.subject_warmth > 0.0 {
                            let rg_warm = ((px[0] - px[2]) / luma).clamp(0.0, 1.0);
                            let lum_aff = (luma / (luma + 0.06)).clamp(0.0, 1.0);
                            m * (0.38 + 0.62 * rg_warm) * lum_aff
                        } else {
                            m
                        };
                        px[0] *= g * (1.0 + 0.16 * lm.subject_warmth * warm_m);
                        px[1] *= g * (1.0 + 0.04 * lm.subject_warmth * warm_m);
                        px[2] *= g * (1.0 - 0.15 * lm.subject_warmth * warm_m);
                    }
                }

                // 3. Bottom foreground gradient burn (darkens flat foreground rocks/clutter to funnel eye up to subject)
                if lm.fg_ev.abs() > 1e-4 && y > fg_start {
                    let t = ((y - fg_start) / (1.0 - fg_start).max(0.05)).clamp(0.0, 1.0);
                    let m = t * t * (3.0 - 2.0 * t);
                    if m > 1e-4 {
                        let g = 2.0f32.powf(lm.fg_ev * m);
                        px[0] *= g;
                        px[1] *= g;
                        px[2] *= g;
                    }
                }

                // 4. Strictly Monotonic Inverse-Subject Background Burn (v8.3):
                //    - Driven by heavily low-pass blurred spatial luminance (sigma = 7.5% of image) so dark shadow
                //      regions (hair/denim/pines) stay protected (~28% burn) while bright background regions dim smoothly
                //      as a cohesive unit with ZERO edge rings or tonal inversion!
                //    - Above y0=0.35, applies a STRICTLY MONOTONIC Reinhard shoulder y' = y0 + (y-y0)/(1 + k*(y-y0))
                //      (dy'/dy > 0 everywhere -> mathematically impossible to solarize bokeh blobs!).
                if lm.bg_ev.abs() > 1e-4 {
                    let y_aspect = if h > w { 0.72 } else { 1.0 };
                    let dx = (x - lm.subject_cx) * 1.12;
                    let dy = (y - lm.subject_cy) * y_aspect;
                    let d2 = (dx * dx + dy * dy) * inv_r2;
                    let bg_w = (1.0 - (-0.38 * d2).exp()).clamp(0.0, 1.0);
                    if bg_w > 1e-4 {
                        if lm.bg_ev < 0.0 {
                            let smooth_y = bg_smooth_luma.as_ref().map(|v| v[i]).unwrap_or(0.5);
                            // Smooth spatial weight: 0.28 in dark shadow zones -> 1.0 in bright bokeh zones
                            let region_w = (0.28 + 0.72 * ((smooth_y - 0.12) / 0.55).clamp(0.0, 1.0)) * bg_w;
                            let g = 2.0f32.powf(lm.bg_ev * region_w);
                            px[0] *= g;
                            px[1] *= g;
                            px[2] *= g;
                            // Strictly monotonic soft-knee shoulder on extreme HDR background highlights (y0=0.58 keeps
                            // twilight snow/glacier/sky airy luminous while taming blazing night bokeh walls cleanly!)
                            let y_after = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).max(1e-6);
                            let y0 = 0.58f32;
                            if y_after > y0 {
                                let k = ((-lm.bg_ev) * 0.48 * bg_w).clamp(0.0, 1.8);
                                let excess = y_after - y0;
                                let y_comp = y0 + excess / (1.0 + k * excess);
                                let sc = (y_comp / y_after).clamp(0.20, 1.0);
                                px[0] *= sc;
                                px[1] *= sc;
                                px[2] *= sc;
                            }
                        } else {
                            let g = 2.0f32.powf(lm.bg_ev * bg_w);
                            px[0] *= g;
                            px[1] *= g;
                            px[2] *= g;
                        }
                    }
                }
            });
    }

    let dr_adapt = ((6.2 - analysis.dynamic_range_stops) * 0.018).clamp(-0.05, 0.07);
    let eff_contrast = (look.tone.contrast + dr_adapt).max(0.78);
    let hl_roll = look.tone.highlight_rolloff;
    let bp = look.tone.black_point;

    // White-point anchor: scale AgX diffuse peak so clean clouds/highlights reach ~0.97 instead of dull 0.85 gray
    let ref_peak = agx_tonemap([2.2, 2.2, 2.2], eff_contrast, hl_roll, 0.94)[0].clamp(0.78, 0.99);
    let wp_scale = (0.975 / ref_peak).clamp(1.0, 1.14);

    // High specular shoulder (0.93+): keeps clean skies & whites airy bright (245-252) while rolling off extreme peaks
    let knee = (0.94 - hl_roll.clamp(0.0, 0.8) * 0.04).clamp(0.90, 0.95);
    let headroom = (1.0 - knee).max(0.05);
    let post_sh = (look.tone.shadow_lift - 0.12).clamp(0.0, 0.85) * 0.22;

    let mut srgb = RgbBuffer::new(w, h);
    srgb.data
        .par_chunks_exact_mut(3)
        .zip(work.data.par_chunks_exact(3))
        .for_each(|(dst, src)| {
            let mut mapped = agx_tonemap([src[0], src[1], src[2]], eff_contrast, hl_roll, 0.94);
            for ch in mapped.iter_mut() {
                let v = (*ch * wp_scale).max(0.0);
                *ch = if v <= knee {
                    v
                } else {
                    let over = v - knee;
                    (knee + headroom * (over / (over + headroom))).clamp(0.0, 0.996)
                };
            }
            dst[0] = mapped[0];
            dst[1] = mapped[1];
            dst[2] = mapped[2];
        });

    // Scene-Adaptive Full-Span White & Black Anchoring (unlocks full 3..249 ink-wash tonal span on overcast/misty scenes
    // without ever crushing already-dark backlit architecture!)
    let mut hist = [0u64; 1024];
    let n_pix = (w * h).max(1) as u64;
    for px in srgb.data.chunks_exact(3) {
        let luma = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).clamp(0.0, 1.0);
        let bin = ((luma * 1023.0) as usize).min(1023);
        hist[bin] += 1;
    }
    let mut acc = 0u64;
    let mut p01 = 0.0f32;
    let mut p99 = 1.0f32;
    let mut got_p01 = false;
    let t01 = (n_pix as f64 * 0.01) as u64;
    let t99 = (n_pix as f64 * 0.99) as u64;
    for (b, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if !got_p01 && acc >= t01 {
            p01 = b as f32 / 1023.0;
            got_p01 = true;
        }
        if acc >= t99 {
            p99 = b as f32 / 1023.0;
            break;
        }
    }

    // 1. Adaptive white stretch (v8.5): lifts compressed twilight/misty skies & chalky bokeh (p99 down to 0.50)
    //    cleanly toward airy 0.90..0.976 headroom so snow peaks & 500T specular bokeh breathe instead of looking dim gray!
    let target_white = (0.86 + ((p99 - 0.52) / 0.36).clamp(0.0, 1.0) * 0.116).clamp(0.86, 0.976);
    let white_gain = if p99 > 0.50 && p99 < 0.972 && eff_contrast >= 0.98 {
        (target_white / p99).clamp(1.0, 1.28)
    } else {
        1.0
    };
    // 2. Adaptive black anchor: pulls veiled milky shadows (p01 > target) down to velvety ink-black (~3-8/255)
    //    across landscapes & night street, while softening on shaded high-DR portraits (subject_ev >= 0.15)
    //    so black outfits & hair keep rich fabric texture instead of crushing into cobblestones!
    let shaded_portrait_guard = if look.local.subject_ev >= 0.15 { 0.40 } else { 1.0 };
    let black_floor = if bp > 0.0 && look.tone.matte_lift < 0.005 {
        let target_p01 = (0.012 - bp * 0.45).clamp(0.003, 0.012);
        let excess_veil = (p01 - target_p01).max(0.0);
        ((excess_veil * (bp * 64.0).clamp(0.0, 0.94)).min(0.068)) * shaded_portrait_guard
    } else {
        0.0
    };

    if white_gain > 1.001 || black_floor > 1e-4 || post_sh > 1e-4 {
        let denom = (1.0 - black_floor).max(0.5);
        srgb.data.par_chunks_exact_mut(3).for_each(|px| {
            for ch in px.iter_mut() {
                let mut x = *ch;
                if black_floor > 1e-4 {
                    // Smooth ink-toe anchor: pulls veiled shadows cleanly to black while tapering fast above midtones
                    let veil_w = (1.0 - x).powf(1.8);
                    x = ((x - black_floor * veil_w) / denom).clamp(0.0, 1.0);
                }
                if white_gain > 1.001 {
                    let v = x * white_gain;
                    x = if v <= 0.94 {
                        v
                    } else {
                        let over = v - 0.94;
                        (0.94 + 0.06 * (over / (over + 0.06))).clamp(0.0, 0.996)
                    };
                }
                if post_sh > 1e-4 && x > 0.0 && x < 0.35 {
                    let w_sh = (x / 0.045).clamp(0.0, 1.0)
                        * (1.0 - (x / 0.35).clamp(0.0, 1.0)).powi(2);
                    x = (x + post_sh * w_sh).clamp(0.0, 1.0);
                }
                *ch = x;
            }
        });
    }

    // Optional Atmospheric Dehaze (cuts fog/mist veiling glare + restores color depth)
    let dehaze = look.tone.dehaze.clamp(-0.5, 1.0);
    if dehaze.abs() > 1e-4 {
        let sigma_d = ((w.max(h) as f32) / 36.0).max(12.0);
        let dark: Vec<f32> = srgb
            .data
            .chunks_exact(3)
            .map(|px| px[0].min(px[1]).min(px[2]))
            .collect();
        let veiling = gaussian_blur_plane(&dark, w, h, sigma_d);
        let airlight = 0.94f32;
        srgb.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, px)| {
                let veil = veiling[i].clamp(0.0, 0.78);
                let t = (1.0 - dehaze * 0.62 * veil).clamp(0.32, 1.35);
                for ch in px.iter_mut() {
                    let recovered = ((*ch - airlight) / t + airlight).clamp(0.0, 1.0);
                    *ch = recovered;
                }
            });
    }

    // ========================================================================
    // Stage 4: Custom Per-Channel & Master Tone Curves (Lightroom PV2012-style)
    //          + Luminance-Only Micro-Contrast
    // ========================================================================
    let lut_r = build_curve_lut(&look.curves.red);
    let lut_g = build_curve_lut(&look.curves.green);
    let lut_b = build_curve_lut(&look.curves.blue);
    let lut_m = build_curve_lut(&look.curves.master);
    if lut_r.is_some() || lut_g.is_some() || lut_b.is_some() || lut_m.is_some() {
        srgb.data.par_chunks_exact_mut(3).for_each(|px| {
            if let Some(ref lr) = lut_r {
                px[0] = eval_lut(lr, px[0]);
            }
            if let Some(ref lg) = lut_g {
                px[1] = eval_lut(lg, px[1]);
            }
            if let Some(ref lb) = lut_b {
                px[2] = eval_lut(lb, px[2]);
            }
            if let Some(ref lm) = lut_m {
                px[0] = eval_lut(lm, px[0]);
                px[1] = eval_lut(lm, px[1]);
                px[2] = eval_lut(lm, px[2]);
            }
        });
    }

    if look.tone.micro_contrast.abs() > 1e-4 {
        // 2-Scale Edge-Safe Structural Clarity (fine texture + broad sculptural 3D depth, zero edge haloing)
        let sigma_fine = ((w.max(h) as f32) / 150.0).max(3.5);
        let sigma_mid = ((w.max(h) as f32) / 34.0).max(14.0);
        let luma = srgb.luminance();
        let blur_fine = gaussian_blur_plane(&luma, w, h, sigma_fine);
        let blur_mid = gaussian_blur_plane(&luma, w, h, sigma_mid);
        let mc = look.tone.micro_contrast * 1.12;
        srgb.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, px)| {
                let y = luma[i];
                let d_fine = y - blur_fine[i];
                let d_mid = y - blur_mid[i];
                // Soft edge-preserving suppression prevents bright/dark halos around silhouettes & roofs
                let d_fine_s = d_fine / (1.0 + d_fine.abs() * 3.5);
                let d_mid_s = d_mid / (1.0 + d_mid.abs() * 4.5);
                let detail = 0.60 * d_fine_s + 0.40 * d_mid_s;
                // Midtone + lower-shadow toe clarity (gives dark pine canopies & wet boulders tactile medium-format
                // texture in y in [0.04, 0.26] while keeping true black y < 0.02 anchored!)
                let mid_mask = (4.0 * y * (1.0 - y)).clamp(0.0, 1.0);
                let toe_mask = ((y - 0.025) / 0.06).clamp(0.0, 1.0) * (1.0 - ((y - 0.10) / 0.22).clamp(0.0, 1.0));
                let clarity_mask = (mid_mask + 0.45 * toe_mask).clamp(0.0, 1.15);
                let y_adj = (y + detail * mc * clarity_mask).clamp(0.0, 1.0);
                let sc = (y_adj / y.max(1e-4)).clamp(0.58, 1.70);
                px[0] = (px[0] * sc).clamp(0.0, 1.0);
                px[1] = (px[1] * sc).clamp(0.0, 1.0);
                px[2] = (px[2] * sc).clamp(0.0, 1.0);
            });
    }

    // ========================================================================
    // Stage 5: OKLab / OKLCh Perceptual Grading
    // (6-Axis Color Mixer + Skin Shield + Subtractive Density + 3-Way Split Tone)
    // ========================================================================
    // Perceptual OKLCh centers for standard artist bands
    let hsl_centers: [(&str, f32); 6] = [
        ("red", 29.0),
        ("orange", 55.0),
        ("yellow", 105.0),
        ("green", 142.0),
        ("cyan", 195.0),
        ("blue", 264.0),
    ];
    let active_bands: Vec<(f32, HSLBand)> = hsl_centers
        .iter()
        .filter_map(|&(name, center)| {
            look.color.hsl.get(name).and_then(|b| {
                if b.hue_shift != 0.0 || b.sat_scale != 1.0 || b.lum_shift != 0.0 {
                    Some((center, b.clone()))
                } else {
                    None
                }
            })
        })
        .collect();

    let st = &look.split_tone;
    let st_piv = (0.52 + st.balance * 0.35).clamp(0.28, 0.76);
    let sh_rad = artist_hue_to_oklch(st.shadow_hue).to_radians();
    let mid_rad = artist_hue_to_oklch(st.midtone_hue).to_radians();
    let hl_rad = artist_hue_to_oklch(st.highlight_hue).to_radians();

    srgb.data.par_chunks_exact_mut(3).for_each(|px| {
        let lin = [
            srgb_to_linear_scalar(px[0]),
            srgb_to_linear_scalar(px[1]),
            srgb_to_linear_scalar(px[2]),
        ];
        let lab = linear_srgb_to_oklab(lin);
        let [mut l, mut c, mut hh] = oklab_to_oklch(lab);

        // Perceptual skin-tone shield (OKLCh warm skin hue ~44° +/- 24°, moderate chroma)
        let skin_w = oklch_hue_weight(hh, 44.0, 24.0)
            * (c / 0.04).clamp(0.0, 1.0)
            * ((0.18 - c) / 0.12).clamp(0.0, 1.0)
            * (l / 0.25).clamp(0.0, 1.0);
        // Correct Sony 3x3 matrix +3° yellow-olive skin shift back toward warm rosy Portra skin
        if look.color.skin_protect > 0.3 && skin_w > 0.01 {
            hh -= 2.5 * skin_w * look.color.skin_protect;
        }
        let skin_shield = 1.0 - look.color.skin_protect * skin_w;

        // 1. 6-Axis Perceptual OKLCh Color Mixer
        let mut h_delta = 0.0f32;
        let mut c_mult = 1.0f32;
        let mut l_delta = 0.0f32;
        for (center, band) in &active_bands {
            let wt = oklch_hue_weight(hh, *center, 44.0);
            if wt > 0.0 {
                h_delta += wt * band.hue_shift;
                c_mult *= 1.0 + wt * (band.sat_scale - 1.0);
                l_delta += wt * band.lum_shift;
            }
        }
        hh = (hh + h_delta).rem_euclid(360.0);

        // 2. Global Saturation + Perceptual Vibrance + Cool-Highlight Silver-Ivory Rolloff & Cobalt Restraint (v8.9)
        let vib = 1.0 + look.color.vibrance * (1.0 - (c / 0.22).clamp(0.0, 1.0)) * skin_shield;
        c = (c * c_mult * look.color.saturation * vib).clamp(0.0, 0.37);
        // Silver-ivory highlight rolloff (l > 0.54, h in [205°, 260°]): pulls snow veins, glaciers & roofs
        // from cyan-blue veil back to crisp luminous silver-ivory against misty cyan-teal water!
        if l > 0.54 {
            let cool_hi = oklch_hue_weight(hh, 228.0, 42.0) * ((l - 0.54) / 0.32).clamp(0.0, 1.0);
            c *= 1.0 - 0.34 * cool_hi;
        }
        // Tame overly electric cobalt-blue sky/water chroma (h in [225°, 265°], l > 0.38) toward misty Kohki film
        if l > 0.38 && look.color.skin_protect < 0.78 {
            let cob_w = oklch_hue_weight(hh, 246.0, 26.0) * ((l - 0.38) / 0.20).clamp(0.0, 1.0);
            c *= 1.0 - 0.16 * cob_w;
        }
        // Rich filmic crimson density on landscape red accents (e.g. canoes — prevents hot neon-pinkish red!)
        if look.color.skin_protect < 0.78 && c > 0.13 {
            let red_w = oklch_hue_weight(hh, 26.0, 18.0) * ((c - 0.13) / 0.08).clamp(0.0, 1.0);
            if red_w > 0.01 {
                let ex = c - 0.13;
                c = 0.13 + ex / (1.0 + 4.5 * ex * red_w);
                hh = (hh + 3.0 * red_w).rem_euclid(360.0);
                l = (l - 0.015 * red_w).clamp(0.0, 1.0);
            }
        }

        // 3. Subtractive Film Color Density + Landscape Dark-Emerald Conifer Lift (v9.0)
        if look.color.color_density > 0.0 {
            l *= 1.0 - look.color.color_density * 0.45 * c.powf(1.3);
        }
        // Gentle Oklab shadow-toe lift on landscapes (L in [0.025, 0.28], skin_protect < 0.78) + dark-emerald conifer
        // preservation (h in [115°, 215°]) so pine forests open into velvety dark-emerald while true blacks L<0.025 stay anchored!
        if look.color.skin_protect < 0.78 && l > 0.025 && l < 0.28 {
            let toe_w = ((l - 0.025) / 0.050).clamp(0.0, 1.0) * ((0.28 - l) / 0.12).clamp(0.0, 1.0);
            let conifer_w = oklch_hue_weight(hh, 165.0, 52.0) * toe_w;
            l = (l + 0.032 * toe_w + 0.038 * conifer_w).clamp(0.0, 1.0);
            c = (c * (1.0 + 0.24 * conifer_w)).clamp(0.0, 0.37);
        }
        // Band lightness shift weighted by chroma so neutrals stay untouched (use finer 0.035 threshold for positive
        // lifts so dark low-chroma evergreen pines can open into textured emerald instead of staying clipped black!)
        let l_chroma_w = if l_delta > 0.0 {
            (c / 0.035).clamp(0.0, 1.0)
        } else {
            (c / 0.08).clamp(0.0, 1.0)
        };
        l = (l + l_delta * 0.36 * l_chroma_w).clamp(0.0, 1.0);

        let mut graded_lab = oklch_to_oklab([l, c, hh]);

        // 4. 3-Way Perceptual Split Toning in OKLab (a, b) — zero luminance distortion!
        let sh_w = ((st_piv - l) / st_piv.max(1e-3)).clamp(0.0, 1.0).powf(1.5);
        let hl_w = ((l - st_piv) / (1.0 - st_piv).max(1e-3))
            .clamp(0.0, 1.0)
            .powf(1.5);
        let mid_w = (1.0 - sh_w - hl_w).clamp(0.0, 1.0);
        // Smooth taper at pure black/white (keeps bright airy skies clean white while letting midtones take rich jade-teal)
        let end_taper = (4.0 * l * (1.0 - l)).clamp(0.0, 1.0).powf(0.85);

        // Cool-only neutral-boosted split-tone purity: low-chroma mist/water/fog gets 1.65x stronger celadon/teal tint,
        // while warm highlight tints (golden-hour sand/clouds) stay 1.0x so sunlit sand stays creamy Portra peach!
        let low_chroma = 1.0 - (c / 0.10).clamp(0.0, 1.0);
        let mid_cool = st.midtone_hue >= 140.0 && st.midtone_hue <= 265.0;
        let hl_cool = st.highlight_hue >= 140.0 && st.highlight_hue <= 265.0;
        let mid_nb = if mid_cool { 1.0 + 0.65 * low_chroma } else { 1.0 };
        let hl_nb = if hl_cool { 1.0 + 0.65 * low_chroma } else { 1.0 };

        let mut da = 0.0f32;
        let mut db = 0.0f32;
        if st.shadow_sat > 1e-4 {
            let amp = sh_w * skin_shield * st.shadow_sat * 0.16;
            da += sh_rad.cos() * amp;
            db += sh_rad.sin() * amp;
        }
        if st.midtone_sat > 1e-4 {
            let amp = mid_w * skin_shield * mid_nb * st.midtone_sat * 0.24;
            da += mid_rad.cos() * amp;
            db += mid_rad.sin() * amp;
        }
        if st.highlight_sat > 1e-4 {
            let amp = hl_w * hl_nb * st.highlight_sat * 0.18;
            da += hl_rad.cos() * amp;
            db += hl_rad.sin() * amp;
        }
        graded_lab[1] += da * end_taper;
        graded_lab[2] += db * end_taper;

        // 4b. POST-SPLIT-TONE Final OKLCh Cinema Finishing (v9.0 — runs AFTER split toning so NOTHING can re-pink
        //     skin, re-boost green arm spill, or re-tint lower-left violet/indigo shadows!):
        let [mut fl, mut fc, mut fh] = oklab_to_oklch(graded_lab);
        let mut modified_final = false;

        // (i) Portrait Mixed-Light Skin Cone + Olive/Green Spill Killer (strictly skin_protect >= 0.78 -> zero landscape bleed!)
        if look.color.skin_protect >= 0.78 && fl > 0.20 && fl < 0.92 && fc > 0.020 {
            let p_sp = ((look.color.skin_protect - 0.72) / 0.13).clamp(0.0, 1.0); // 100% strength at 0.85+!
            let wide_skin = oklch_hue_weight(fh, 40.0, 32.0)
                * ((fl - 0.20) / 0.14).clamp(0.0, 1.0)
                * ((0.92 - fl) / 0.10).clamp(0.0, 1.0);
            if wide_skin > 0.02 {
                let sp = p_sp * wide_skin;
                if fc > 0.068 && fc < 0.24 {
                    let taper = ((0.24 - fc) / 0.05).clamp(0.0, 1.0);
                    let ex = fc - 0.068;
                    let c_comp = 0.068 + ex / (1.0 + 18.0 * ex);
                    fc += (c_comp - fc) * sp * taper;
                    fl = (fl + 0.018 * sp * taper).clamp(0.0, 0.96);
                }
                if fl > 0.46 {
                    let hi_t = ((fl - 0.46) / 0.34).clamp(0.0, 1.0);
                    fc *= 1.0 - 0.28 * hi_t * sp;
                }
                // Strong clockwise coral-to-golden-peach hue bend (60% pull toward 51°!)
                if fh < 48.0 && fh > 18.0 {
                    fh += (51.0 - fh) * 0.60 * sp;
                } else if fh > 66.0 && fh < 80.0 {
                    fh -= (fh - 66.0) * 0.28 * sp;
                }
                modified_final = true;
            }
            // Full-strength chartreuse/olive/green spill neutralizer (v9.1: covers yellow-green 90°-130° AND
            // emerald-green 130°-172° up to c < 0.32 in skin/dress midtones L in [0.22, 0.76], cuts chroma 75%
            // AND gently rotates residual chartreuse/olive spill toward warm neutral skin ~54°; spares bright bokeh L>0.76!)
            if fc < 0.32 && fl > 0.22 && fl < 0.76 {
                let spill_w = oklch_hue_weight(fh, 128.0, 46.0)
                    * ((0.32 - fc) / 0.06).clamp(0.0, 1.0)
                    * ((fl - 0.22) / 0.08).clamp(0.0, 1.0)
                    * ((0.76 - fl) / 0.10).clamp(0.0, 1.0);
                if spill_w > 0.01 {
                    let eff = spill_w * p_sp;
                    fc *= 1.0 - 0.78 * eff;
                    fh = fh + (54.0 - fh) * 0.45 * eff;
                    modified_final = true;
                }
            }
        }

        // (ii) Deep-Shadow Violet/Indigo-Slate Killer & Grounding (h in [235°, 325°], L < 0.48)
        if fl < 0.48 && fc > 0.006 {
            let vio_w = oklch_hue_weight(fh, 276.0, 52.0) * ((0.48 - fl) / 0.18).clamp(0.0, 1.0);
            if vio_w > 0.01 {
                fc *= 1.0 - 0.85 * vio_w;
                fh = fh + (204.0 - fh) * 0.60 * vio_w;
                let ground_w = ((0.34 - fl) / 0.16).clamp(0.0, 1.0) * vio_w;
                fl = (fl - 0.025 * ground_w).clamp(0.0, 1.0);
                modified_final = true;
            }
        }

        if modified_final {
            graded_lab = oklch_to_oklab([fl, fc, fh]);
        }

        let out_lin = oklab_to_linear_srgb(graded_lab);
        px[0] = linear_to_srgb_scalar(out_lin[0]);
        px[1] = linear_to_srgb_scalar(out_lin[1]);
        px[2] = linear_to_srgb_scalar(out_lin[2]);
    });

    // ========================================================================
    // Stage 6: Matte Toe Lift + Optical Vignette + Organic Film Grain + Sharpen
    // ========================================================================
    let matte = look.tone.matte_lift;
    if matte > 0.0 {
        srgb.data.par_iter_mut().for_each(|v| {
            *v = (matte + *v * (1.0 - matte)).clamp(0.0, 1.0);
        });
    }

    let vig_s = look.optics.vignette_strength;
    if vig_s > 1e-4 {
        let inv_w = 2.0 / (w.max(2) - 1) as f32;
        let inv_h = 2.0 / (h.max(2) - 1) as f32;
        srgb.data
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let ny = y as f32 * inv_h - 1.0;
                for x in 0..w {
                    let nx = x as f32 * inv_w - 1.0;
                    let r2 = ((nx * nx + ny * ny) * 0.5).clamp(0.0, 1.5);
                    let vig = 1.0 - vig_s * r2.powf(1.35);
                    let idx = x * 3;
                    row[idx] = (row[idx] * vig).clamp(0.0, 1.0);
                    row[idx + 1] = (row[idx + 1] * vig).clamp(0.0, 1.0);
                    row[idx + 2] = (row[idx + 2] * vig).clamp(0.0, 1.0);
                }
            });
    }

    let grain_amt = look.optics.grain_amount;
    if grain_amt > 1e-4 {
        let g_size = look.optics.grain_size.max(1.0);
        let gh = ((h as f32 / g_size).round() as usize).max(16);
        let gw = ((w as f32 / g_size).round() as usize).max(16);

        let mut rng = StdRng::seed_from_u64(seed);
        let mut grid = vec![0.0f32; gw * gh * 3];
        for px in grid.chunks_exact_mut(3) {
            let mono: f32 = StandardNormal.sample(&mut rng);
            let cr: f32 = StandardNormal.sample(&mut rng);
            let cg: f32 = StandardNormal.sample(&mut rng);
            let cb: f32 = StandardNormal.sample(&mut rng);
            px[0] = mono + 0.20 * cr;
            px[1] = mono + 0.20 * cg;
            px[2] = mono + 0.20 * cb;
        }

        let scale_y = (gh - 1) as f32 / (h.max(2) - 1) as f32;
        let scale_x = (gw - 1) as f32 / (w.max(2) - 1) as f32;
        srgb.data
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let gy = ((y as f32 * scale_y).round() as usize).min(gh - 1);
                for x in 0..w {
                    let gx = ((x as f32 * scale_x).round() as usize).min(gw - 1);
                    let gidx = (gy * gw + gx) * 3;
                    let idx = x * 3;
                    let luma = 0.2126 * row[idx] + 0.7152 * row[idx + 1] + 0.0722 * row[idx + 2];
                    let mask = (4.0 * luma * (1.0 - luma)).clamp(0.12, 1.0) * grain_amt;
                    row[idx] = (row[idx] + grid[gidx] * mask).clamp(0.0, 1.0);
                    row[idx + 1] = (row[idx + 1] + grid[gidx + 1] * mask).clamp(0.0, 1.0);
                    row[idx + 2] = (row[idx + 2] + grid[gidx + 2] * mask).clamp(0.0, 1.0);
                }
            });
    }

    if look.optics.output_sharpen > 1e-4 {
        let luma = srgb.luminance();
        let blur = gaussian_blur_plane(&luma, w, h, 0.9);
        let amt = look.optics.output_sharpen * 1.3;
        srgb.data
            .par_chunks_exact_mut(3)
            .enumerate()
            .for_each(|(i, px)| {
                let y = luma[i];
                let y_sharp = (y + (y - blur[i]) * amt).clamp(0.0, 1.0);
                let ratio = (y_sharp / y.max(1e-4)).clamp(0.7, 1.4);
                px[0] = (px[0] * ratio).clamp(0.0, 1.0);
                px[1] = (px[1] * ratio).clamp(0.0, 1.0);
                px[2] = (px[2] * ratio).clamp(0.0, 1.0);
            });
    }

    // ========================================================================
    // Stage 7: Auto-Horizon Leveling & Aspect-Preserving Inscribed Crop
    // ========================================================================
    let rot_deg = look.geometry.rotate_deg.clamp(-8.0, 8.0);
    if rot_deg.abs() > 0.08 && w >= 16 && h >= 16 {
        let theta = rot_deg.to_radians();
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let abs_cos = cos_t.abs();
        let abs_sin = sin_t.abs();
        let wf = w as f32;
        let hf = h as f32;
        // Exact largest aspect-preserving inscribed rectangle (zero black corners!)
        let aspect_max = (wf / hf).max(hf / wf);
        let inv_scale = 1.0 / (abs_cos + abs_sin * aspect_max);
        let cx = (wf - 1.0) * 0.5;
        let cy = (hf - 1.0) * 0.5;
        let mut rotated = vec![0.0f32; w * h * 3];
        rotated
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                let dy = (y as f32 - cy) * inv_scale;
                for x in 0..w {
                    let dx = (x as f32 - cx) * inv_scale;
                    // Positive rot_deg = clockwise rotation of image -> inverse maps (dx, dy) by -theta
                    let sx = (cx + dx * cos_t + dy * sin_t).clamp(0.0, wf - 1.001);
                    let sy = (cy - dx * sin_t + dy * cos_t).clamp(0.0, hf - 1.001);
                    let x0 = sx.floor() as usize;
                    let y0 = sy.floor() as usize;
                    let x1 = (x0 + 1).min(w - 1);
                    let y1 = (y0 + 1).min(h - 1);
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let i00 = (y0 * w + x0) * 3;
                    let i10 = (y0 * w + x1) * 3;
                    let i01 = (y1 * w + x0) * 3;
                    let i11 = (y1 * w + x1) * 3;
                    let didx = x * 3;
                    for c in 0..3 {
                        let top = srgb.data[i00 + c] + (srgb.data[i10 + c] - srgb.data[i00 + c]) * fx;
                        let bot = srgb.data[i01 + c] + (srgb.data[i11 + c] - srgb.data[i01 + c]) * fx;
                        row[didx + c] = top + (bot - top) * fy;
                    }
                }
            });
        srgb = RgbBuffer::from_vec(w, h, rotated);
    }

    // ========================================================================
    // Stage 8: 50MP Frequency-Separated OKLab Neural Delta Transfer (AutoLab v10.0)
    // Transfers semantic chroma (Δa, Δb) + broad low-frequency lighting mood (ΔL_low)
    // from a pixel-aligned AI guide (e.g. Nano Banana) directly onto the full-res
    // 50MP image while preserving 100% of original high-frequency RAW micro-detail.
    // ========================================================================
    let n_strength = look.neural.strength.clamp(0.0, 1.0);
    if n_strength > 1e-3 && !look.neural.guide_path.is_empty() && !look.neural.base_path.is_empty()
    {
        if let (Ok(base_dyn), Ok(guide_dyn)) = (
            image::open(&look.neural.base_path),
            image::open(&look.neural.guide_path),
        ) {
            let base_rgb = base_dyn.to_rgb8();
            let gw = base_rgb.width() as usize;
            let gh = base_rgb.height() as usize;
            if gw >= 16 && gh >= 16 {
                let guide_rgb = if guide_dyn.width() as usize == gw && guide_dyn.height() as usize == gh
                {
                    guide_dyn.to_rgb8()
                } else {
                    guide_dyn
                        .resize_exact(gw as u32, gh as u32, image::imageops::FilterType::CatmullRom)
                        .to_rgb8()
                };

                let n_pix = gw * gh;
                let mut dl = vec![0.0f32; n_pix];
                let mut da = vec![0.0f32; n_pix];
                let mut db = vec![0.0f32; n_pix];

                let b_raw = base_rgb.as_raw();
                let g_raw = guide_rgb.as_raw();
                for i in 0..n_pix {
                    let o = i * 3;
                    let b_lin = [
                        srgb_to_linear_scalar(b_raw[o] as f32 / 255.0),
                        srgb_to_linear_scalar(b_raw[o + 1] as f32 / 255.0),
                        srgb_to_linear_scalar(b_raw[o + 2] as f32 / 255.0),
                    ];
                    let g_lin = [
                        srgb_to_linear_scalar(g_raw[o] as f32 / 255.0),
                        srgb_to_linear_scalar(g_raw[o + 1] as f32 / 255.0),
                        srgb_to_linear_scalar(g_raw[o + 2] as f32 / 255.0),
                    ];
                    let b_lab = linear_srgb_to_oklab(b_lin);
                    let g_lab = linear_srgb_to_oklab(g_lin);
                    dl[i] = g_lab[0] - b_lab[0];
                    da[i] = g_lab[1] - b_lab[1];
                    db[i] = g_lab[2] - b_lab[2];
                }

                // Low-pass filter ΔL strongly so 100% of 50MP high-frequency RAW detail is preserved;
                // gently smooth Δa/Δb to eliminate any JPEG/diffusion micro-blocking on 50MP upsample.
                let dl_low = gaussian_blur_plane(&dl, gw, gh, 3.5);
                let da_smooth = gaussian_blur_plane(&da, gw, gh, 1.2);
                let db_smooth = gaussian_blur_plane(&db, gw, gh, 1.2);

                let luma_w = n_strength * look.neural.luma_strength.clamp(0.0, 1.0);
                let chroma_w = n_strength;
                let gwf = gw as f32;
                let ghf = gh as f32;
                let wf = w.max(2) as f32;
                let hf = h.max(2) as f32;

                srgb.data
                    .par_chunks_exact_mut(w * 3)
                    .enumerate()
                    .for_each(|(y, row)| {
                        let gy = ((y as f32 / (hf - 1.0)) * (ghf - 1.0)).clamp(0.0, ghf - 1.001);
                        let y0 = gy.floor() as usize;
                        let y1 = (y0 + 1).min(gh - 1);
                        let fy = gy - y0 as f32;
                        let row0 = y0 * gw;
                        let row1 = y1 * gw;

                        for x in 0..w {
                            let gx =
                                ((x as f32 / (wf - 1.0)) * (gwf - 1.0)).clamp(0.0, gwf - 1.001);
                            let x0 = gx.floor() as usize;
                            let x1 = (x0 + 1).min(gw - 1);
                            let fx = gx - x0 as f32;

                            let i00 = row0 + x0;
                            let i10 = row0 + x1;
                            let i01 = row1 + x0;
                            let i11 = row1 + x1;

                            let bilerp = |plane: &[f32]| -> f32 {
                                let top = plane[i00] + (plane[i10] - plane[i00]) * fx;
                                let bot = plane[i01] + (plane[i11] - plane[i01]) * fx;
                                top + (bot - top) * fy
                            };

                            let d_l = bilerp(&dl_low);
                            let d_a = bilerp(&da_smooth);
                            let d_b = bilerp(&db_smooth);

                            let idx = x * 3;
                            let lin = [
                                srgb_to_linear_scalar(row[idx]),
                                srgb_to_linear_scalar(row[idx + 1]),
                                srgb_to_linear_scalar(row[idx + 2]),
                            ];
                            let mut lab = linear_srgb_to_oklab(lin);
                            // Gentle shadow/highlight anchor so pure blacks & speculars don't clip harshly
                            let end_anchor = (lab[0] / 0.06).clamp(0.25, 1.0)
                                * ((1.0 - lab[0]) / 0.06).clamp(0.25, 1.0);
                            lab[0] = (lab[0] + d_l * luma_w * end_anchor).clamp(0.0, 1.0);
                            lab[1] += d_a * chroma_w;
                            lab[2] += d_b * chroma_w;

                            let out_lin = oklab_to_linear_srgb(lab);
                            row[idx] = linear_to_srgb_scalar(out_lin[0].clamp(0.0, 1.0));
                            row[idx + 1] = linear_to_srgb_scalar(out_lin[1].clamp(0.0, 1.0));
                            row[idx + 2] = linear_to_srgb_scalar(out_lin[2].clamp(0.0, 1.0));
                        }
                    });
            }
        }
    }

    PipelineResult { srgb, analysis }
}
