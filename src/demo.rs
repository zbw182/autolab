//! Synthetic HDR twilight street scene generator for testing & look tuning.

use crate::image_buf::{linear_to_srgb_buf, RgbBuffer};
use crate::kitty::rgb_buf_to_image;
use anyhow::Result;
use std::path::{Path, PathBuf};

pub fn generate_synthetic_scene(output_png: &Path, width: usize, height: usize) -> Result<PathBuf> {
    if let Some(parent) = output_png.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut buf = RgbBuffer::new(width, height);
    let aspect = height as f32 / width as f32;

    for y_idx in 0..height {
        let y = y_idx as f32 / (height - 1) as f32;
        for x_idx in 0..width {
            let x = x_idx as f32 / (width - 1) as f32;
            let idx = (y_idx * width + x_idx) * 3;

            let (mut r, mut g, mut b) = if y < 0.55 {
                let t = (y / 0.55).clamp(0.0, 1.0);
                (
                    0.04 + 0.14 * t.powf(2.2),
                    0.07 + 0.12 * t.powf(1.8),
                    0.18 + 0.10 * (1.0 - t),
                )
            } else {
                let sg = ((y - 0.55) / 0.45).clamp(0.0, 1.0);
                (
                    0.025 + 0.02 * (1.0 - sg),
                    0.030 + 0.025 * (1.0 - sg),
                    0.045 + 0.035 * (1.0 - sg),
                )
            };

            // Buildings
            if (x < 0.28 && y > 0.18 && y < 0.62) || (x > 0.68 && y > 0.12 && y < 0.60) {
                r = 0.018;
                g = 0.022;
                b = 0.030;
            }
            // Foliage
            if x > 0.28 && x < 0.42 && y > 0.44 && y < 0.58 {
                r = 0.045;
                g = 0.135;
                b = 0.040;
            }
            // Skin-tone subject patch
            if ((x - 0.54).powi(2) / 0.0025 + (y - 0.56).powi(2) / 0.008) < 1.0 {
                r = 0.34;
                g = 0.19;
                b = 0.12;
            }
            // Streetlamps + wet reflections
            for &(lx, ly, rad) in &[(0.32f32, 0.30f32, 0.022f32), (0.64, 0.28, 0.026)] {
                let d2 = (x - lx).powi(2) + ((y - ly) * aspect).powi(2);
                let glow = (-d2 / (rad * rad)).exp();
                r += glow * 1.45;
                g += glow * 1.05;
                b += glow * 0.42;

                if y >= 0.55 {
                    let d2_ref = (x - lx).powi(2) / 0.0012 + (y - 0.76).powi(2) / 0.018;
                    let refl = (-d2_ref).exp();
                    r += refl * 0.35;
                    g += refl * 0.22;
                    b += refl * 0.08;
                }
            }
            // Neon signs
            if x > 0.08 && x < 0.20 && y > 0.36 && y < 0.43 {
                r = 0.12;
                g = 0.85;
                b = 0.95;
            }
            if x > 0.74 && x < 0.86 && y > 0.32 && y < 0.40 {
                r = 0.95;
                g = 0.14;
                b = 0.18;
            }

            buf.data[idx] = (r * 0.65).clamp(0.0, 1.0);
            buf.data[idx + 1] = (g * 0.65).clamp(0.0, 1.0);
            buf.data[idx + 2] = (b * 0.65).clamp(0.0, 1.0);
        }
    }

    let srgb = linear_to_srgb_buf(&buf);
    let im = rgb_buf_to_image(&srgb);
    im.save(output_png)?;
    Ok(output_png.to_path_buf())
}
