//! Linear float32 RGB image buffer, sRGB transfer functions, and fast Rayon-parallel Gaussian blur.

use rayon::prelude::*;

#[derive(Debug, Clone)]
pub struct RgbBuffer {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB float32: len == width * height * 3
    pub data: Vec<f32>,
}

impl RgbBuffer {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0.0; width * height * 3],
        }
    }

    pub fn from_vec(width: usize, height: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), width * height * 3);
        Self {
            width,
            height,
            data,
        }
    }

    #[inline]
    pub fn num_pixels(&self) -> usize {
        self.width * self.height
    }

    /// Fast strided decimation downsample so preview pipelines run in milliseconds.
    pub fn downsample_to_max_edge(&self, max_edge: usize) -> Self {
        let longest = self.width.max(self.height);
        if longest <= max_edge || max_edge == 0 {
            return self.clone();
        }
        let step = (longest / max_edge).max(1);
        if step <= 1 {
            return self.clone();
        }
        let new_w = (self.width + step - 1) / step;
        let new_h = (self.height + step - 1) / step;
        let mut out = vec![0.0f32; new_w * new_h * 3];
        out.par_chunks_mut(new_w * 3)
            .enumerate()
            .for_each(|(ny, row)| {
                let sy = (ny * step).min(self.height - 1);
                let src_row = sy * self.width * 3;
                for nx in 0..new_w {
                    let sx = (nx * step).min(self.width - 1);
                    let sidx = src_row + sx * 3;
                    let didx = nx * 3;
                    row[didx] = self.data[sidx];
                    row[didx + 1] = self.data[sidx + 1];
                    row[didx + 2] = self.data[sidx + 2];
                }
            });
        Self::from_vec(new_w, new_h, out)
    }

    pub fn luminance(&self) -> Vec<f32> {
        self.data
            .par_chunks_exact(3)
            .map(|px| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2])
            .collect()
    }
}

#[inline]
pub fn srgb_to_linear_scalar(v: f32) -> f32 {
    let x = v.max(0.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_scalar(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

pub fn linear_to_srgb_buf(buf: &RgbBuffer) -> RgbBuffer {
    let data: Vec<f32> = buf
        .data
        .par_iter()
        .map(|&v| linear_to_srgb_scalar(v))
        .collect();
    RgbBuffer::from_vec(buf.width, buf.height, data)
}

/// Build a 1D normalized Gaussian kernel truncated at 3*sigma.
fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil().max(1.0) as usize;
    let size = radius * 2 + 1;
    let mut k = vec![0.0f32; size];
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for i in 0..size {
        let x = i as f32 - radius as f32;
        let w = (-x * x * inv_2s2).exp();
        k[i] = w;
        sum += w;
    }
    for v in &mut k {
        *v /= sum;
    }
    k
}

/// Fast Rayon-parallel separable Gaussian blur on a single-channel plane.
pub fn gaussian_blur_plane(src: &[f32], width: usize, height: usize, sigma: f32) -> Vec<f32> {
    if sigma < 0.25 || width == 0 || height == 0 {
        return src.to_vec();
    }
    let kernel = gaussian_kernel_1d(sigma);
    let radius = kernel.len() / 2;

    // Horizontal pass
    let mut tmp = vec![0.0f32; width * height];
    tmp.par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let row_off = y * width;
            for x in 0..width {
                let mut acc = 0.0f32;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sx = (x as isize + ki as isize - radius as isize)
                        .clamp(0, width as isize - 1) as usize;
                    acc += src[row_off + sx] * kw;
                }
                out_row[x] = acc;
            }
        });

    // Vertical pass
    let mut dst = vec![0.0f32; width * height];
    dst.par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            for x in 0..width {
                let mut acc = 0.0f32;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sy = (y as isize + ki as isize - radius as isize)
                        .clamp(0, height as isize - 1) as usize;
                    acc += tmp[sy * width + x] * kw;
                }
                out_row[x] = acc;
            }
        });

    dst
}
