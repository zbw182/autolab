//! Scene-referred linear image analysis: regime classification, auto-EV, auto-WB, sharpness.

use crate::config::{AutoExposureConfig, WhiteBalanceConfig};
use crate::image_buf::RgbBuffer;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct SceneAnalysis {
    pub regime: String,
    pub median_luma: f32,
    pub log_mean_luma: f32,
    pub p01: f32,
    pub p05: f32,
    pub p95: f32,
    pub p99: f32,
    pub p995: f32,
    pub dynamic_range_stops: f32,
    pub clipped_highlight_pct: f32,
    pub crushed_shadow_pct: f32,
    pub sharpness_score: f32,
    pub recommended_ev: f32,
    pub wb_gains: [f32; 3],
}

fn percentile_sorted(sorted: &[f32], pct: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0) * (sorted.len() - 1) as f32).clamp(0.0, (sorted.len() - 1) as f32);
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = idx - lo as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn round_n(v: f32, decimals: i32) -> f32 {
    let f = 10.0f32.powi(decimals);
    (v * f).round() / f
}

pub fn analyze_scene(
    linear: &RgbBuffer,
    ae_cfg: &AutoExposureConfig,
    wb_cfg: &WhiteBalanceConfig,
) -> SceneAnalysis {
    let sample = linear.downsample_to_max_edge(512);
    let sw = sample.width;
    let sh = sample.height;
    let n = sample.num_pixels().max(1);

    let mut lumas = Vec::with_capacity(n);
    let mut log_sum = 0.0f64;
    let mut clipped_cnt = 0usize;
    let mut crushed_cnt = 0usize;

    // Neutral midtone accumulator for Shades-of-Gray (Minkowski p=4) WB
    let mut illum_sum = [0.0f64; 3];
    let mut neutral_cnt = 0usize;

    for px in sample.data.chunks_exact(3) {
        let r = px[0].max(0.0);
        let g = px[1].max(0.0);
        let b = px[2].max(0.0);
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        lumas.push(y);
        log_sum += (y.max(1e-4) as f64).ln();
        if y > 0.98 {
            clipped_cnt += 1;
        }
        if y < 0.005 {
            crushed_cnt += 1;
        }

        let c_max = r.max(g).max(b);
        let c_min = r.min(g).min(b);
        let chroma = (c_max - c_min) / (c_max + 1e-5);
        if y > 0.02 && y < 0.85 && chroma < 0.45 {
            let rr = r.clamp(1e-4, 1.0) as f64;
            let gg = g.clamp(1e-4, 1.0) as f64;
            let bb = b.clamp(1e-4, 1.0) as f64;
            illum_sum[0] += rr.powi(4);
            illum_sum[1] += gg.powi(4);
            illum_sum[2] += bb.powi(4);
            neutral_cnt += 1;
        }
    }

    // Perceptual Laplacian variance for sharpness
    let perc: Vec<f32> = lumas.iter().map(|&y| y.clamp(0.0, 1.0).sqrt()).collect();
    let mut lap_vals = Vec::with_capacity(n);
    if sw >= 3 && sh >= 3 {
        for y in 1..(sh - 1) {
            for x in 1..(sw - 1) {
                let c = perc[y * sw + x];
                let lap = perc[(y - 1) * sw + x]
                    + perc[(y + 1) * sw + x]
                    + perc[y * sw + (x - 1)]
                    + perc[y * sw + (x + 1)]
                    - 4.0 * c;
                lap_vals.push(lap as f64);
            }
        }
    }
    let sharpness = if !lap_vals.is_empty() {
        let mean = lap_vals.iter().sum::<f64>() / lap_vals.len() as f64;
        let var = lap_vals
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / lap_vals.len() as f64;
        (var * 10000.0) as f32
    } else {
        0.0
    };

    lumas.sort_by(|a, b| a.total_cmp(b));
    let p01 = percentile_sorted(&lumas, 1.0);
    let p05 = percentile_sorted(&lumas, 5.0);
    let p50 = percentile_sorted(&lumas, 50.0);
    let p95 = percentile_sorted(&lumas, 95.0);
    let p99 = percentile_sorted(&lumas, 99.0);
    let p995 = percentile_sorted(&lumas, 99.5);

    let log_mean = (log_sum / n as f64).exp() as f32;
    let dr_stops = (p99.max(1e-4) / p01.max(1e-4)).log2();
    let clipped_hl = (clipped_cnt as f32 / n as f32) * 100.0;
    let crushed_sh = (crushed_cnt as f32 / n as f32) * 100.0;

    // 1. Lighting regime classification
    let (regime, target_key) = if log_mean < 0.055 && (p995 > 0.25 || dr_stops > 6.5) {
        ("night_urban", ae_cfg.night_target_key)
    } else if log_mean > 0.26 && p05 > 0.04 {
        ("high_key", ae_cfg.highkey_target_key)
    } else if dr_stops > 7.5 {
        ("high_contrast", ae_cfg.target_key * 0.92)
    } else {
        ("balanced", ae_cfg.target_key)
    };

    // 2. Goal-seeking Auto-EV that respects intentional low-key / moody camera metering
    let recommended_ev = if ae_cfg.enabled {
        let anchor = (0.65 * log_mean + 0.35 * p50).max(1e-3);
        let mut raw_ev = (target_key / anchor).log2();

        // For low-key / night scenes, dampen aggressive auto-boost so moody portraits
        // and night streets don't get washed out into gray shadow noise.
        if regime == "night_urban" {
            let damp = if p995 > 0.08 { 0.40 } else { 0.65 };
            raw_ev *= damp;
            raw_ev = raw_ev.clamp(-1.0, 1.15);
        }

        if p995 > 1e-3 {
            let hl_ceiling = (1.10 / p995).log2();
            if raw_ev > hl_ceiling {
                raw_ev = (1.0 - ae_cfg.highlight_protect) * raw_ev
                    + ae_cfg.highlight_protect * hl_ceiling;
            }
        }
        raw_ev.clamp(ae_cfg.max_ev_cut, ae_cfg.max_ev_boost) + ae_cfg.ev_bias
    } else {
        ae_cfg.ev_bias
    };

    // 3. Mood-safe Damped Shades-of-Gray WB
    // Automatically scale back WB correction when few neutral pixels exist (e.g., red light / neon / sunset)
    let neutral_ratio = neutral_cnt as f32 / n as f32;
    let wb_gains = if neutral_cnt > 250 && neutral_ratio > 0.12 && wb_cfg.auto_correct_strength > 0.0 {
        let cnt = neutral_cnt as f64;
        let ir = (illum_sum[0] / cnt).powf(0.25) as f32;
        let ig = (illum_sum[1] / cnt).powf(0.25) as f32;
        let ib = (illum_sum[2] / cnt).powf(0.25) as f32;
        let raw_r = (ig / ir.max(1e-4)).clamp(0.78, 1.28);
        let raw_b = (ig / ib.max(1e-4)).clamp(0.78, 1.28);
        let confidence = ((neutral_ratio - 0.12) / 0.30).clamp(0.0, 1.0);
        let s = (wb_cfg.auto_correct_strength * confidence).clamp(0.0, 1.0);
        [
            round_n(1.0 + s * (raw_r - 1.0), 4),
            1.0,
            round_n(1.0 + s * (raw_b - 1.0), 4),
        ]
    } else {
        [1.0, 1.0, 1.0]
    };

    SceneAnalysis {
        regime: regime.to_string(),
        median_luma: round_n(p50, 5),
        log_mean_luma: round_n(log_mean, 5),
        p01: round_n(p01, 5),
        p05: round_n(p05, 5),
        p95: round_n(p95, 5),
        p99: round_n(p99, 5),
        p995: round_n(p995, 5),
        dynamic_range_stops: round_n(dr_stops, 2),
        clipped_highlight_pct: round_n(clipped_hl, 2),
        crushed_shadow_pct: round_n(crushed_sh, 2),
        sharpness_score: round_n(sharpness, 2),
        recommended_ev: round_n(recommended_ev, 3),
        wb_gains,
    }
}
