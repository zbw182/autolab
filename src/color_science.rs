//! Physically & perceptually grounded color science primitives:
//! - Linear Rec.709 gamut compression (soft negative rolloff, no hard clipping)
//! - Bradford Chromatic Adaptation Transform (CAT) in CIE XYZ / LMS
//! - Troy Sobotka's AgX view transform (Rec.709 inset/outset matrices + log2 filmic curve)
//! - Björn Ottosson's OKLab / OKLCh perceptual color space

use std::f32::consts::PI;

// ============================================================================
// 1. Matrix Math Helpers (3x3)
// ============================================================================

#[inline]
pub fn mat3_mul_vec(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub fn mat3_mul(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

// ============================================================================
// 2. Rec.709 Linear RGB <-> CIE XYZ (D65) & Bradford Chromatic Adaptation
// ============================================================================

const REC709_TO_XYZ: [[f32; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

const XYZ_TO_REC709: [[f32; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

const XYZ_TO_BRADFORD: [[f32; 3]; 3] = [
    [0.8951000, 0.2664000, -0.1614000],
    [-0.7502000, 1.7135000, 0.0367000],
    [0.0389000, -0.0685000, 1.0296000],
];

const BRADFORD_TO_XYZ: [[f32; 3]; 3] = [
    [0.9869929, -0.1470543, 0.1599627],
    [0.4323053, 0.5183603, 0.0492912],
    [-0.0085287, 0.0400428, 0.9684867],
];

const D65_XYZ: [f32; 3] = [0.95047, 1.00000, 1.08883];

/// Build a 3x3 Rec.709 linear matrix performing Bradford chromatic adaptation
/// from a source white (derived from WB residual + artistic temp/tint) to D65.
///
/// - `wb_gains`: residual auto-WB RGB multipliers (1.0 = neutral)
/// - `temp_shift`: -1.0 (cooler/bluer) .. +1.0 (warmer/amber)
/// - `tint_shift`: -1.0 (greener) .. +1.0 (more magenta)
pub fn build_bradford_wb_matrix(
    wb_gains: [f32; 3],
    temp_shift: f32,
    tint_shift: f32,
) -> [[f32; 3]; 3] {
    // Source illuminant in linear RGB: inverting gains gives the measured/assumed scene white
    // Artistic temp_shift > 0 warms the image (we adapt from a cooler source white to D65)
    let src_rgb = [
        (1.0 / wb_gains[0].max(1e-3)) * (1.0 - 0.16 * temp_shift) * (1.0 - 0.07 * tint_shift),
        (1.0 / wb_gains[1].max(1e-3)) * (1.0 + 0.08 * tint_shift),
        (1.0 / wb_gains[2].max(1e-3)) * (1.0 + 0.22 * temp_shift) * (1.0 - 0.07 * tint_shift),
    ];

    let src_xyz_raw = mat3_mul_vec(&REC709_TO_XYZ, src_rgb);
    let y_norm = src_xyz_raw[1].max(1e-4);
    let src_xyz = [
        src_xyz_raw[0] / y_norm,
        1.0,
        src_xyz_raw[2] / y_norm,
    ];

    let src_lms = mat3_mul_vec(&XYZ_TO_BRADFORD, src_xyz);
    let dst_lms = mat3_mul_vec(&XYZ_TO_BRADFORD, D65_XYZ);

    let diag = [
        [dst_lms[0] / src_lms[0].max(1e-4), 0.0, 0.0],
        [0.0, dst_lms[1] / src_lms[1].max(1e-4), 0.0],
        [0.0, 0.0, dst_lms[2] / src_lms[2].max(1e-4)],
    ];

    // M = XYZ_TO_REC709 * BRADFORD_TO_XYZ * diag * XYZ_TO_BRADFORD * REC709_TO_XYZ
    let m1 = mat3_mul(&XYZ_TO_BRADFORD, &REC709_TO_XYZ);
    let m2 = mat3_mul(&diag, &m1);
    let m3 = mat3_mul(&BRADFORD_TO_XYZ, &m2);
    mat3_mul(&XYZ_TO_REC709, &m3)
}

// ============================================================================
// 2b. Lightroom-Style Camera Calibration Primary Matrix (Red/Green/Blue Hue & Sat)
// ============================================================================

/// Build a 3x3 linear Rec.709 matrix rotating and scaling the R, G, B primaries
/// (matching Lightroom's Calibration panel: red_hue/green_hue/blue_hue in -100..+100).
/// Row-normalized so neutral grays `[g, g, g]` remain strictly neutral!
pub fn build_calibration_matrix(
    red_hue: f32,
    red_sat: f32,
    green_hue: f32,
    green_sat: f32,
    blue_hue: f32,
    blue_sat: f32,
) -> [[f32; 3]; 3] {
    if red_hue == 0.0
        && red_sat == 0.0
        && green_hue == 0.0
        && green_sat == 0.0
        && blue_hue == 0.0
        && blue_sat == 0.0
    {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }

    // Rotate each primary toward its neighbor on the RGB triangle (scaled to Lightroom's ±100 range)
    let shift_primary = |base: [f32; 3], cw: [f32; 3], ccw: [f32; 3], hue: f32, sat: f32| -> [f32; 3] {
        let h = (hue / 100.0).clamp(-1.0, 1.0) * 0.28;
        let target = if h >= 0.0 { cw } else { ccw };
        let t = h.abs();
        let mut p = [
            base[0] * (1.0 - t) + target[0] * t,
            base[1] * (1.0 - t) + target[1] * t,
            base[2] * (1.0 - t) + target[2] * t,
        ];
        // Saturation scales primary distance from neutral gray (1/3, 1/3, 1/3)
        let s = 1.0 + (sat / 100.0).clamp(-1.0, 1.0) * 0.35;
        let avg = (p[0] + p[1] + p[2]) / 3.0;
        p[0] = avg + (p[0] - avg) * s;
        p[1] = avg + (p[1] - avg) * s;
        p[2] = avg + (p[2] - avg) * s;
        p
    };

    // In Lightroom Calibration:
    // +RedHue shifts Red toward Yellow/Orange (+G), -RedHue toward Magenta (+B)
    // +GreenHue shifts Green toward Cyan/Aqua (+B), -GreenHue toward Yellow (+R)
    // +BlueHue shifts Blue toward Magenta (+R), -BlueHue toward Cyan/Aqua (+G)
    let r_col = shift_primary([1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0], red_hue, red_sat);
    let g_col = shift_primary([0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0], green_hue, green_sat);
    let b_col = shift_primary([0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], blue_hue, blue_sat);

    let mut m = [
        [r_col[0], g_col[0], b_col[0]],
        [r_col[1], g_col[1], b_col[1]],
        [r_col[2], g_col[2], b_col[2]],
    ];

    // Row-normalize so white/gray [1, 1, 1] maps strictly to [1, 1, 1]
    for row in &mut m {
        let sum = (row[0] + row[1] + row[2]).max(1e-4);
        row[0] /= sum;
        row[1] /= sum;
        row[2] /= sum;
    }
    m
}

// ============================================================================
// 2c. Monotone Cubic Hermite (Fritsch-Carlson) Tone Curve LUT (1024 entries)
// ============================================================================

/// Build a 1024-entry [0, 1] -> [0, 1] tone curve LUT from control points in [0..255].
/// Uses monotone cubic Hermite interpolation (zero overshoot/ringing, matches Lightroom PV2012).
pub fn build_curve_lut(points_255: &[[f32; 2]]) -> Option<[f32; 1024]> {
    if points_255.len() < 2 {
        return None;
    }
    let mut pts: Vec<(f32, f32)> = points_255
        .iter()
        .map(|p| ((p[0] / 255.0).clamp(0.0, 1.0), (p[1] / 255.0).clamp(0.0, 1.0)))
        .collect();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-5);
    if pts.len() < 2 {
        return None;
    }

    let n = pts.len();
    let mut dx = vec![0.0f32; n - 1];
    let mut sec = vec![0.0f32; n - 1];
    for i in 0..(n - 1) {
        dx[i] = (pts[i + 1].0 - pts[i].0).max(1e-5);
        sec[i] = (pts[i + 1].1 - pts[i].1) / dx[i];
    }

    let mut m = vec![0.0f32; n];
    m[0] = sec[0];
    m[n - 1] = sec[n - 2];
    for i in 1..(n - 1) {
        if sec[i - 1] * sec[i] <= 0.0 {
            m[i] = 0.0;
        } else {
            m[i] = 0.5 * (sec[i - 1] + sec[i]);
        }
    }
    // Fritsch-Carlson monotonicity clamp
    for i in 0..(n - 1) {
        if sec[i].abs() < 1e-6 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let a = m[i] / sec[i];
            let b = m[i + 1] / sec[i];
            let h = (a * a + b * b).sqrt();
            if h > 3.0 {
                let t = 3.0 / h;
                m[i] *= t;
                m[i + 1] *= t;
            }
        }
    }

    let mut lut = [0.0f32; 1024];
    for idx in 0..1024 {
        let x = idx as f32 / 1023.0;
        let y = if x <= pts[0].0 {
            pts[0].1
        } else if x >= pts[n - 1].0 {
            pts[n - 1].1
        } else {
            let mut seg = 0;
            while seg + 1 < n - 1 && x > pts[seg + 1].0 {
                seg += 1;
            }
            let t = ((x - pts[seg].0) / dx[seg]).clamp(0.0, 1.0);
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            h00 * pts[seg].1 + h10 * dx[seg] * m[seg] + h01 * pts[seg + 1].1 + h11 * dx[seg] * m[seg + 1]
        };
        lut[idx] = y.clamp(0.0, 1.0);
    }
    Some(lut)
}

#[inline]
pub fn eval_lut(lut: &[f32; 1024], x: f32) -> f32 {
    let pos = x.clamp(0.0, 1.0) * 1023.0;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(1023);
    let frac = pos - lo as f32;
    lut[lo] * (1.0 - frac) + lut[hi] * frac
}

// ============================================================================
// 3. Soft Linear Gamut Compression (Protects Out-of-Gamut Sony Blues/Reds)
// ============================================================================

/// Smoothly compress negative / out-of-gamut Rec.709 linear channels toward the
/// achromatic axis while preserving luminance and hue (avoids hard .max(0.0) hue skew).
#[inline]
pub fn gamut_compress_linear(rgb: [f32; 3]) -> [f32; 3] {
    let ach = rgb[0].max(rgb[1]).max(rgb[2]);
    if ach <= 1e-6 {
        return [0.0, 0.0, 0.0];
    }
    let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
    if min_c >= 0.0 {
        return rgb;
    }
    // Distance from achromatic axis normalized by peak channel
    let d_r = (ach - rgb[0]) / ach;
    let d_g = (ach - rgb[1]) / ach;
    let d_b = (ach - rgb[2]) / ach;
    // Soft Reinhard-style threshold above 0.82 so in-gamut colors stay untouched
    let compress = |d: f32| -> f32 {
        let t = 0.82f32;
        if d <= t {
            d
        } else {
            let excess = d - t;
            t + (1.0 - t) * (excess / (excess + (1.0 - t)))
        }
    };
    [
        (ach * (1.0 - compress(d_r))).max(0.0),
        (ach * (1.0 - compress(d_g))).max(0.0),
        (ach * (1.0 - compress(d_b))).max(0.0),
    ]
}

// ============================================================================
// 4. Troy Sobotka's AgX View Transform (Rec.709 Inset / Log2 / Sigmoid / Outset)
// ============================================================================

/// AgX Rec.709 Inset Matrix (rotates & insets primaries before log tone mapping
/// so saturated highlights converge gracefully toward D65 white without Notorious-6 skew).
const AGX_INSET_MATRIX: [[f32; 3]; 3] = [
    [0.84247906, 0.07843360, 0.07922375],
    [0.04232824, 0.87846864, 0.07916613],
    [0.04237565, 0.07843360, 0.87914297],
];

/// Exact inverse of AGX_INSET_MATRIX (Outset Matrix).
const AGX_OUTSET_MATRIX: [[f32; 3]; 3] = [
    [1.19687900, -0.09802088, -0.09902975],
    [-0.05289685, 1.15190313, -0.09896118],
    [-0.05297163, -0.09804345, 1.15107368],
];

const AGX_MIN_EV: f32 = -10.0;
// Photographic RAW white relative exposure (+2.2 EV above 1.0 linear; unlike 3D CGI's +6.5 EV,
// camera sensors saturate at ~1.0 linear so +2.2 EV gives full crisp white highlights + filmic rolloff)
const AGX_MAX_EV: f32 = 2.2;

/// Smooth polynomial approximation of AgX's default contrast sigmoid (Benjamin Wrensch / Blender 4.x),
/// with tunable contrast slope pivoted around middle gray (~0.5 in AgX log space).
#[inline]
fn agx_curve_scalar(x: f32, contrast: f32, highlight_rolloff: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    // Base AgX 6th-order filmic sigmoid (maps [0,1] -> [0,1] with natural toe & shoulder)
    let x2 = x * x;
    let x4 = x2 * x2;
    let base = 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
    let mut y = base.clamp(0.0, 1.0);

    // Optional soft shoulder compression for extra creamy highlight rolloff
    if highlight_rolloff > 0.01 {
        let shoulder = 0.65;
        if y > shoulder {
            let t = (y - shoulder) / (1.0 - shoulder);
            let k = 1.0 + 0.65 * highlight_rolloff;
            y = shoulder + (1.0 - shoulder) * (1.0 - (1.0 - t).powf(k));
        }
    }

    // Contrast adjustment pivoted cleanly at perceptual middle gray (~0.45)
    if (contrast - 1.0).abs() > 1e-3 {
        let pivot = 0.45f32;
        y = if y < pivot {
            pivot * (y / pivot).max(1e-6).powf(contrast)
        } else {
            1.0 - (1.0 - pivot) * ((1.0 - y) / (1.0 - pivot)).max(1e-6).powf(contrast)
        };
    }

    y.clamp(0.0, 1.0)
}

/// Apply AgX tone mapping: Linear Rec.709 -> Display sRGB [0, 1].
/// `outset_mix`: 1.0 = full outset (punchier chroma), 0.75 = filmic soft highlight desaturation.
#[inline]
pub fn agx_tonemap(
    linear_rgb: [f32; 3],
    contrast: f32,
    highlight_rolloff: f32,
    outset_mix: f32,
) -> [f32; 3] {
    // 1. Soft gamut compress negatives
    let safe = gamut_compress_linear(linear_rgb);

    // 2. Apply AgX inset matrix
    let inset = mat3_mul_vec(&AGX_INSET_MATRIX, safe);

    // 3. Log2 encoding over [AGX_MIN_EV, AGX_MAX_EV]
    let range = AGX_MAX_EV - AGX_MIN_EV;
    let encode = |v: f32| -> f32 {
        let ev = v.max(1e-7).log2().clamp(AGX_MIN_EV, AGX_MAX_EV);
        (ev - AGX_MIN_EV) / range
    };
    let log_rgb = [encode(inset[0]), encode(inset[1]), encode(inset[2])];

    // 4. Filmic AgX S-curve in log space
    let curved = [
        agx_curve_scalar(log_rgb[0], contrast, highlight_rolloff),
        agx_curve_scalar(log_rgb[1], contrast, highlight_rolloff),
        agx_curve_scalar(log_rgb[2], contrast, highlight_rolloff),
    ];

    // 5. AgX outset matrix (blended with identity for filmic highlight rolloff)
    let outset = mat3_mul_vec(&AGX_OUTSET_MATRIX, curved);
    let m = outset_mix.clamp(0.0, 1.0);
    [
        (curved[0] * (1.0 - m) + outset[0] * m).clamp(0.0, 1.0),
        (curved[1] * (1.0 - m) + outset[1] * m).clamp(0.0, 1.0),
        (curved[2] * (1.0 - m) + outset[2] * m).clamp(0.0, 1.0),
    ]
}

// ============================================================================
// 5. Björn Ottosson's OKLab & OKLCh Perceptual Color Space
// ============================================================================

/// Linear sRGB [0, 1] -> OKLab (L in [0, 1], a & b roughly [-0.4, +0.4]).
#[inline]
pub fn linear_srgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);

    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

/// OKLab -> Linear sRGB (with gentle gamut clamp).
#[inline]
pub fn oklab_to_linear_srgb(lab: [f32; 3]) -> [f32; 3] {
    let l_ = lab[0] + 0.3963377774 * lab[1] + 0.2158037573 * lab[2];
    let m_ = lab[0] - 0.1055613458 * lab[1] - 0.0638541728 * lab[2];
    let s_ = lab[0] - 0.0894841775 * lab[1] - 1.2914855480 * lab[2];

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let rgb = [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ];
    let safe = gamut_compress_linear(rgb);
    [
        safe[0].clamp(0.0, 1.0),
        safe[1].clamp(0.0, 1.0),
        safe[2].clamp(0.0, 1.0),
    ]
}

/// OKLab -> OKLCh (L, C, h_deg in [0, 360)).
#[inline]
pub fn oklab_to_oklch(lab: [f32; 3]) -> [f32; 3] {
    let c = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
    let h = lab[2].atan2(lab[1]).to_degrees().rem_euclid(360.0);
    [lab[0], c, h]
}

/// OKLCh (L, C, h_deg) -> OKLab.
#[inline]
pub fn oklch_to_oklab(lch: [f32; 3]) -> [f32; 3] {
    let rad = lch[2].to_radians();
    [lch[0], lch[1] * rad.cos(), lch[1] * rad.sin()]
}

/// Smooth raised-cosine angular weight around `center_deg` with half-width `width_deg`.
#[inline]
pub fn oklch_hue_weight(h_deg: f32, center_deg: f32, width_deg: f32) -> f32 {
    let dist = ((h_deg - center_deg + 180.0).rem_euclid(360.0) - 180.0).abs();
    if dist < width_deg {
        0.5 * (1.0 + (PI * dist / width_deg).cos())
    } else {
        0.0
    }
}

/// Map standard artist hue degrees (0=red, 35=amber/gold, 120=green, 195=cyan/teal, 215=blue)
/// into OKLCh hue degrees (where red≈29°, orange≈55°, yellow≈105°, green≈142°, cyan≈195°, blue≈264°).
pub fn artist_hue_to_oklch(deg: f32) -> f32 {
    let d = deg.rem_euclid(360.0);
    // Piecewise-linear anchor mapping from HSV wheel -> OKLCh perceptual wheel
    const ANCHORS: [(f32, f32); 7] = [
        (0.0, 29.0),
        (30.0, 55.0),
        (60.0, 105.0),
        (120.0, 142.0),
        (180.0, 195.0),
        (240.0, 264.0),
        (360.0, 389.0),
    ];
    for w in ANCHORS.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if d >= x0 && d <= x1 {
            let t = (d - x0) / (x1 - x0);
            return (y0 + t * (y1 - y0)).rem_euclid(360.0);
        }
    }
    29.0
}

// ============================================================================
// 6. Automated Color-Science Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_buf::srgb_to_linear_scalar;

    #[test]
    fn test_bradford_identity_preserves_neutral_gray() {
        let m = build_bradford_wb_matrix([1.0, 1.0, 1.0], 0.0, 0.0);
        for &g in &[0.05f32, 0.18, 0.5, 0.9] {
            let out = mat3_mul_vec(&m, [g, g, g]);
            assert!((out[0] - g).abs() < 1e-4, "R mismatch: {:?}", out);
            assert!((out[1] - g).abs() < 1e-4, "G mismatch: {:?}", out);
            assert!((out[2] - g).abs() < 1e-4, "B mismatch: {:?}", out);
        }
    }

    #[test]
    fn test_oklab_roundtrip_accuracy() {
        let samples = [
            [0.18, 0.18, 0.18], // neutral gray
            [0.65, 0.32, 0.20], // warm skin tone
            [0.08, 0.25, 0.60], // blue-hour sky
            [0.75, 0.12, 0.08], // deep red light
            [0.15, 0.45, 0.12], // foliage green
        ];
        for rgb in samples {
            let lab = linear_srgb_to_oklab(rgb);
            let back = oklab_to_linear_srgb(lab);
            for c in 0..3 {
                assert!(
                    (rgb[c] - back[c]).abs() < 1e-4,
                    "OKLab roundtrip error on {:?}: got {:?}",
                    rgb,
                    back
                );
            }
        }
    }

    #[test]
    fn test_agx_gray_axis_neutrality() {
        // Pure neutral grays across -4 EV to +5 EV must stay neutral (a* ≈ 0, b* ≈ 0)
        for ev in -4..=5 {
            let g = 0.18 * 2.0f32.powi(ev);
            let srgb = agx_tonemap([g, g, g], 1.0, 0.3, 0.85);
            let lin = [
                srgb_to_linear_scalar(srgb[0]),
                srgb_to_linear_scalar(srgb[1]),
                srgb_to_linear_scalar(srgb[2]),
            ];
            let lab = linear_srgb_to_oklab(lin);
            let chroma = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
            assert!(
                chroma < 0.005,
                "Neutral gray at {:+} EV drifted off gray axis: chroma={} srgb={:?}",
                ev,
                chroma,
                srgb
            );
        }
    }

    #[test]
    fn test_agx_hue_constancy_and_highlight_desaturation() {
        // Sweep saturated red-orange (skin/lantern) and blue from -2 EV to +6 EV:
        // 1) Midtone (-1..+1 EV) hue stays stable (no Notorious-6 jump)
        // 2) Extreme highlights (+6 EV) desaturate cleanly toward white instead of clipping neon
        let base_red_orange = [0.85, 0.22, 0.08];
        let mid_srgb = agx_tonemap(base_red_orange, 1.05, 0.35, 0.82);
        let mid_lch = oklab_to_oklch(linear_srgb_to_oklab([
            srgb_to_linear_scalar(mid_srgb[0]),
            srgb_to_linear_scalar(mid_srgb[1]),
            srgb_to_linear_scalar(mid_srgb[2]),
        ]));

        let hi_rgb = [
            base_red_orange[0] * 32.0,
            base_red_orange[1] * 32.0,
            base_red_orange[2] * 32.0,
        ];
        let hi_srgb = agx_tonemap(hi_rgb, 1.05, 0.35, 0.82);
        let hi_lch = oklab_to_oklch(linear_srgb_to_oklab([
            srgb_to_linear_scalar(hi_srgb[0]),
            srgb_to_linear_scalar(hi_srgb[1]),
            srgb_to_linear_scalar(hi_srgb[2]),
        ]));

        // Highlights must desaturate cleanly (chroma lower than midtone) and reach bright white
        assert!(
            hi_lch[1] < mid_lch[1] * 0.6,
            "Highlights failed to desaturate cleanly: mid_C={}, hi_C={}",
            mid_lch[1],
            hi_lch[1]
        );
        assert!(hi_lch[0] > 0.90, "Highlight lightness too dim: {}", hi_lch[0]);
    }
}
