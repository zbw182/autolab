//! Terminal preview bridge delegating all Kitty / tmux / fzf rendering to `rawcat`.

use crate::image_buf::RgbBuffer;
use anyhow::{anyhow, Result};
use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
use std::io::{Cursor, Write};
use std::path::Path;
use std::process::{Command, Stdio};

pub fn rgb_buf_to_image(buf: &RgbBuffer) -> RgbImage {
    let mut out = vec![0u8; buf.data.len()];
    for (dst, &src) in out.iter_mut().zip(buf.data.iter()) {
        *dst = (src.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    RgbImage::from_raw(buf.width as u32, buf.height as u32, out)
        .expect("RgbBuffer dimensions match RgbImage")
}

pub fn make_comparison_image(before: &RgbImage, after: &RgbImage, gap: u32) -> RgbImage {
    let w = before.width();
    let h = before.height();
    let after_resized = if after.width() != w || after.height() != h {
        image::imageops::resize(after, w, h, FilterType::Triangle)
    } else {
        after.clone()
    };
    let mut canvas = RgbImage::from_pixel(w * 2 + gap, h, image::Rgb([18, 18, 20]));
    image::imageops::overlay(&mut canvas, before, 0, 0);
    image::imageops::overlay(&mut canvas, &after_resized, (w + gap) as i64, 0);
    canvas
}

/// Arrange 4 look previews into a clean 2x2 contact grid.
pub fn make_grid_2x2(imgs: &[RgbImage; 4], gap: u32) -> RgbImage {
    let w = imgs[0].width();
    let h = imgs[0].height();
    let mut canvas = RgbImage::from_pixel(w * 2 + gap, h * 2 + gap, image::Rgb([18, 18, 20]));
    let coords = [(0, 0), (w + gap, 0), (0, h + gap), (w + gap, h + gap)];
    for (im, (x, y)) in imgs.iter().zip(coords.iter()) {
        if im.width() == w && im.height() == h {
            image::imageops::overlay(&mut canvas, im, *x as i64, *y as i64);
        } else {
            let r = image::imageops::resize(im, w, h, FilterType::Triangle);
            image::imageops::overlay(&mut canvas, &r, *x as i64, *y as i64);
        }
    }
    canvas
}

fn find_rawcat() -> Result<std::path::PathBuf> {
    which::which("rawcat").map_err(|_| {
        anyhow!("`rawcat` not found on PATH. Install it with: cargo install rawcat")
    })
}

fn apply_common_flags(
    cmd: &mut Command,
    max_width: u32,
    cols: Option<u32>,
    tmux_passthrough: Option<bool>,
    wait: bool,
) {
    cmd.args(["-w", &max_width.to_string()]);
    if let Some(c) = cols.filter(|&c| c > 0) {
        cmd.args(["--cols", &c.to_string()]);
    }
    match tmux_passthrough {
        Some(true) => {
            cmd.arg("--tmux");
        }
        Some(false) => {
            cmd.arg("--no-tmux");
        }
        None => {}
    }
    if wait {
        cmd.arg("--wait");
    }
}

/// Delegate ungraded RAW preview straight to `rawcat`.
pub fn preview_file_via_rawcat(
    path: &Path,
    max_width: u32,
    cols: Option<u32>,
    full_decode: bool,
    tmux_passthrough: Option<bool>,
    wait: bool,
) -> Result<()> {
    let rawcat = find_rawcat()?;
    let mut cmd = Command::new(rawcat);
    cmd.arg("-i");
    if full_decode {
        cmd.arg("--full-decode");
    }
    apply_common_flags(&mut cmd, max_width, cols, tmux_passthrough, wait);
    cmd.arg(path);
    let status = cmd.status()?;
    if !status.success() {
        return Err(anyhow!("rawcat exited with {}", status));
    }
    Ok(())
}

/// Pipe an in-memory graded image (as fast PNG) straight into `rawcat -`.
pub fn display_image_via_rawcat(
    image: &RgbImage,
    max_width: u32,
    cols: Option<u32>,
    tmux_passthrough: Option<bool>,
    wait: bool,
) -> Result<usize> {
    let rawcat = find_rawcat()?;
    let resized = if max_width > 0 && image.width() > max_width {
        let ratio = max_width as f32 / image.width() as f32;
        let new_h = ((image.height() as f32 * ratio).round() as u32).max(1);
        image::imageops::resize(image, max_width, new_h, FilterType::Triangle)
    } else {
        image.clone()
    };

    let mut png_bytes = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new_with_quality(
        Cursor::new(&mut png_bytes),
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::Sub,
    );
    DynamicImage::ImageRgb8(resized).write_with_encoder(encoder)?;

    let mut cmd = Command::new(rawcat);
    apply_common_flags(&mut cmd, max_width, cols, tmux_passthrough, wait);
    cmd.arg("-");
    cmd.stdin(Stdio::piped());
    let mut child = cmd.spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&png_bytes)?;
    }
    let _ = child.wait();
    Ok(png_bytes.len())
}

pub fn clear_via_rawcat(tmux_passthrough: Option<bool>) -> Result<()> {
    let rawcat = find_rawcat()?;
    let mut cmd = Command::new(rawcat);
    cmd.arg("--clear");
    match tmux_passthrough {
        Some(true) => {
            cmd.arg("--tmux");
        }
        Some(false) => {
            cmd.arg("--no-tmux");
        }
        None => {}
    }
    let _ = cmd.status()?;
    Ok(())
}
