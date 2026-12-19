//! Pure-Rust Sony ARW / camera RAW decoder via `rawler`, embedded preview extractor,
//! and raster image loader/exporter.

use crate::image_buf::{srgb_to_linear_scalar, RgbBuffer};
use anyhow::{anyhow, Context, Result};
use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rawler::decoders::{Orientation, RawDecodeParams};
use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use rawler::rawsource::RawSource;
use rayon::prelude::*;
use serde::Serialize;
use std::path::{Path, PathBuf};

pub const RAW_EXTENSIONS: &[&str] = &[
    "arw", "srf", "sr2", // Sony
    "dng", "nef", "cr2", "cr3", "raf", "orf", "rw2", "pef",
];
pub const RASTER_EXTENSIONS: &[&str] = &["tif", "tiff", "png", "jpg", "jpeg", "webp"];

pub fn is_raw_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|e| RAW_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn is_supported_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|e| {
            let low = e.to_ascii_lowercase();
            RAW_EXTENSIONS.contains(&low.as_str()) || RASTER_EXTENSIONS.contains(&low.as_str())
        })
        .unwrap_or(false)
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageMetadata {
    pub filename: String,
    pub extension: String,
    pub make: Option<String>,
    pub model: Option<String>,
    pub decoded_shape: [usize; 2],
}

pub struct LoadedImage {
    pub linear_rgb: RgbBuffer,
    #[allow(dead_code)]
    pub source_path: PathBuf,
    pub is_raw: bool,
    pub metadata: ImageMetadata,
}

fn apply_orientation(buf: RgbBuffer, orient: Orientation) -> RgbBuffer {
    let w = buf.width;
    let h = buf.height;
    let (nw, nh) = match orient {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Transpose
        | Orientation::Transverse => (h, w),
        Orientation::Normal
        | Orientation::Unknown
        | Orientation::HorizontalFlip
        | Orientation::VerticalFlip
        | Orientation::Rotate180 => (w, h),
    };
    if matches!(orient, Orientation::Normal | Orientation::Unknown) {
        return buf;
    }

    let mut out = vec![0.0f32; nw * nh * 3];
    out.par_chunks_mut(nw * 3).enumerate().for_each(|(dy, row)| {
        for dx in 0..nw {
            let (sx, sy) = match orient {
                Orientation::HorizontalFlip => (w - 1 - dx, dy),
                Orientation::VerticalFlip => (dx, h - 1 - dy),
                Orientation::Rotate180 => (w - 1 - dx, h - 1 - dy),
                Orientation::Rotate90 => (dy, h - 1 - dx),      // 90° CW (EXIF 6)
                Orientation::Rotate270 => (w - 1 - dy, dx),     // 90° CCW (EXIF 8)
                Orientation::Transpose => (dy, dx),             // EXIF 5
                Orientation::Transverse => (w - 1 - dy, h - 1 - dx), // EXIF 7
                Orientation::Normal | Orientation::Unknown => (dx, dy),
            };
            let sidx = (sy * w + sx) * 3;
            let didx = dx * 3;
            row[didx] = buf.data[sidx];
            row[didx + 1] = buf.data[sidx + 1];
            row[didx + 2] = buf.data[sidx + 2];
        }
    });

    RgbBuffer::from_vec(nw, nh, out)
}

fn read_raw_orientation(
    decoder: &dyn rawler::decoders::Decoder,
    rawsource: &RawSource,
    params: &RawDecodeParams,
    fallback: Orientation,
) -> Orientation {
    if let Ok(md) = decoder.raw_metadata(rawsource, params) {
        if let Some(code) = md.exif.orientation {
            let o = Orientation::from_u16(code);
            if !matches!(o, Orientation::Unknown) {
                return o;
            }
        }
    }
    fallback
}

fn apply_orientation_rgb_image(img: RgbImage, orient: Orientation) -> RgbImage {
    match orient {
        Orientation::Normal | Orientation::Unknown => img,
        Orientation::HorizontalFlip => image::imageops::flip_horizontal(&img),
        Orientation::VerticalFlip => image::imageops::flip_vertical(&img),
        Orientation::Rotate180 => image::imageops::rotate180(&img),
        Orientation::Rotate90 => image::imageops::rotate90(&img),
        Orientation::Rotate270 => image::imageops::rotate270(&img),
        Orientation::Transpose => image::imageops::flip_horizontal(&image::imageops::rotate90(&img)),
        Orientation::Transverse => {
            image::imageops::flip_horizontal(&image::imageops::rotate270(&img))
        }
    }
}

/// Fast ~15ms preview loader for interactive grading (`autolab preview` / `autolab grid`):
/// extracts the camera's embedded JPEG preview, applies EXIF orientation, resizes to `max_edge`,
/// and linearizes to float32 RGB — skipping 50MP Bayer demosaic (~45x faster!).
/// Falls back to full `load_image` if no embedded preview exists.
pub fn load_preview_linear(path: &Path, max_edge: u32) -> Result<LoadedImage> {
    if is_raw_path(path) {
        if let Ok(rawsource) = RawSource::new(path) {
            if let Ok(decoder) = rawler::get_decoder(&rawsource) {
                let params = RawDecodeParams::default();
                if let Some(dyn_img) = decoder
                    .preview_image(&rawsource, &params)
                    .ok()
                    .flatten()
                    .or_else(|| decoder.full_image(&rawsource, &params).ok().flatten())
                    .or_else(|| decoder.thumbnail_image(&rawsource, &params).ok().flatten())
                {
                    let orient = read_raw_orientation(
                        decoder.as_ref(),
                        &rawsource,
                        &params,
                        Orientation::Normal,
                    );
                    let mut rgb8 = apply_orientation_rgb_image(dyn_img.to_rgb8(), orient);
                    let longest = rgb8.width().max(rgb8.height());
                    if max_edge > 0 && longest > max_edge {
                        let scale = max_edge as f32 / longest as f32;
                        let nw = ((rgb8.width() as f32 * scale).round() as u32).max(1);
                        let nh = ((rgb8.height() as f32 * scale).round() as u32).max(1);
                        rgb8 = image::imageops::resize(&rgb8, nw, nh, FilterType::Triangle);
                    }
                    let w = rgb8.width() as usize;
                    let h = rgb8.height() as usize;
                    let linear_data: Vec<f32> = rgb8
                        .as_raw()
                        .par_iter()
                        .map(|&b| srgb_to_linear_scalar(b as f32 / 255.0))
                        .collect();
                    let filename = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown")
                        .to_string();
                    let ext = path
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    return Ok(LoadedImage {
                        linear_rgb: RgbBuffer::from_vec(w, h, linear_data),
                        source_path: path.to_path_buf(),
                        is_raw: true,
                        metadata: ImageMetadata {
                            filename,
                            extension: format!(".{}", ext),
                            make: None,
                            model: None,
                            decoded_shape: [h, w],
                        },
                    });
                }
            }
        }
    }
    let loaded = load_image(path, true)?;
    let small = loaded.linear_rgb.downsample_to_max_edge(max_edge as usize);
    Ok(LoadedImage {
        linear_rgb: small,
        ..loaded
    })
}

/// Load a Sony .ARW (or other RAW) into true linear float32 RGB via `rawler`,
/// or fall back to standard raster loading via `image`.
pub fn load_image(path: &Path, half_size: bool) -> Result<LoadedImage> {
    let filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if is_raw_path(path) {
        let rawsource = RawSource::new(path)
            .with_context(|| format!("Failed to open RAW {}", path.display()))?;
        let decoder = rawler::get_decoder(&rawsource)
            .map_err(|e| anyhow!("rawler failed to find decoder for {}: {}", path.display(), e))?;
        let params = RawDecodeParams::default();
        let raw_img = decoder
            .raw_image(&rawsource, &params, false)
            .map_err(|e| anyhow!("rawler failed to decode {}: {}", path.display(), e))?;
        let make = Some(raw_img.make.clone()).filter(|s| !s.is_empty());
        let model = Some(raw_img.model.clone()).filter(|s| !s.is_empty());
        let orientation =
            read_raw_orientation(decoder.as_ref(), &rawsource, &params, raw_img.orientation);

        // Scene-referred linear develop (omitting ProcessingStep::SRgb!)
        let developer = RawDevelop::new_with(&[
            ProcessingStep::Rescale,
            ProcessingStep::Demosaic,
            ProcessingStep::FujiRotate,
            ProcessingStep::CropActiveArea,
            ProcessingStep::WhiteBalance,
            ProcessingStep::Calibrate,
            ProcessingStep::CropDefault,
        ]);
        let intermediate = developer
            .develop_intermediate(&raw_img)
            .map_err(|e| anyhow!("rawler develop failed: {}", e))?;

        let mut buf = match intermediate {
            Intermediate::ThreeColor(pixels) => {
                let dim = pixels.dim();
                RgbBuffer::from_vec(dim.w, dim.h, pixels.flatten())
            }
            Intermediate::Monochrome(pixels) => {
                let dim = pixels.dim();
                let mut rgb = Vec::with_capacity(dim.w * dim.h * 3);
                for &v in &pixels.data {
                    rgb.push(v);
                    rgb.push(v);
                    rgb.push(v);
                }
                RgbBuffer::from_vec(dim.w, dim.h, rgb)
            }
            Intermediate::FourColor(pixels) => {
                let dim = pixels.dim();
                let flat = pixels.flatten();
                let mut rgb = Vec::with_capacity(dim.w * dim.h * 3);
                for chunk in flat.chunks_exact(4) {
                    rgb.push(chunk[0]);
                    rgb.push(chunk[1]);
                    rgb.push(chunk[2]);
                }
                RgbBuffer::from_vec(dim.w, dim.h, rgb)
            }
        };

        buf = apply_orientation(buf, orientation);
        if half_size {
            let target = (buf.width.max(buf.height) / 2).max(1);
            buf = buf.downsample_to_max_edge(target);
        }

        let meta = ImageMetadata {
            filename,
            extension: format!(".{}", ext),
            make,
            model,
            decoded_shape: [buf.height, buf.width],
        };
        return Ok(LoadedImage {
            linear_rgb: buf,
            source_path: path.to_path_buf(),
            is_raw: true,
            metadata: meta,
        });
    }

    // Standard raster path (PNG, JPEG, TIFF, WebP)
    let dyn_img = image::open(path)
        .with_context(|| format!("Failed to open image {}", path.display()))?;
    let rgb8 = dyn_img.to_rgb8();
    let w = rgb8.width() as usize;
    let h = rgb8.height() as usize;
    let linear_data: Vec<f32> = rgb8
        .as_raw()
        .par_iter()
        .map(|&b| srgb_to_linear_scalar(b as f32 / 255.0))
        .collect();
    let mut buf = RgbBuffer::from_vec(w, h, linear_data);
    if half_size {
        let target = (buf.width.max(buf.height) / 2).max(1);
        buf = buf.downsample_to_max_edge(target);
    }

    let meta = ImageMetadata {
        filename,
        extension: format!(".{}", ext),
        make: None,
        model: None,
        decoded_shape: [buf.height, buf.width],
    };
    Ok(LoadedImage {
        linear_rgb: buf,
        source_path: path.to_path_buf(),
        is_raw: false,
        metadata: meta,
    })
}

/// Save sRGB float32 [0, 1] buffer with subtle TPDF dither & optional Lanczos resize.
pub fn save_image(
    srgb: &RgbBuffer,
    output_path: &Path,
    fmt: &str,
    quality: u8,
    max_edge: Option<u32>,
) -> Result<(u32, u32)> {
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    // Rayon-parallel fast deterministic hash dither (replaces single-threaded ChaCha20 StdRng over 150M samples!)
    let bytes: Vec<u8> = srgb
        .data
        .par_iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut x = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = ((x ^ (x >> 31)) >> 40) as f32 * (1.0 / 16_777_216.0); // [0, 1)
            let dither = (u - 0.5) / 255.0;
            ((v + dither).clamp(0.0, 1.0) * 255.0).round() as u8
        })
        .collect();

    let mut im = RgbImage::from_raw(srgb.width as u32, srgb.height as u32, bytes)
        .ok_or_else(|| anyhow!("Failed to construct output RgbImage"))?;

    if let Some(limit) = max_edge {
        let longest = im.width().max(im.height());
        if longest > limit && limit > 0 {
            let scale = limit as f32 / longest as f32;
            let nw = ((im.width() as f32 * scale).round() as u32).max(1);
            let nh = ((im.height() as f32 * scale).round() as u32).max(1);
            im = image::imageops::resize(&im, nw, nh, FilterType::Lanczos3);
        }
    }

    let dims = (im.width(), im.height());
    match fmt.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => {
            let f = std::fs::File::create(output_path)?;
            let mut bw = std::io::BufWriter::with_capacity(1 << 20, f);
            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut bw, quality);
            enc.encode_image(&DynamicImage::ImageRgb8(im))?;
        }
        "png" => {
            im.save_with_format(output_path, image::ImageFormat::Png)?;
        }
        "tif" | "tiff" => {
            im.save_with_format(output_path, image::ImageFormat::Tiff)?;
        }
        other => anyhow::bail!("Unsupported output format: {}", other),
    }

    Ok(dims)
}
