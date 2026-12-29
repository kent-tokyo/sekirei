//! Cuts a page image into text lines and prepares each for the network.

use crate::model::HEIGHT;

/// An 8-bit grayscale image, row by row.
#[derive(Clone, Copy, Debug)]
pub struct Gray<'a> {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// `width * height` luma values.
    pub pixels: &'a [u8],
}

/// A prepared line: `HEIGHT x width`, background 0 and ink 1.
pub(crate) struct Line {
    pub width: usize,
    pub data: Vec<f32>,
}

/// Contrast-normalized ink (0 to 1), whatever the colours of the page.
fn ink(image: Gray) -> Vec<f32> {
    let mut histogram = [0usize; 256];
    for &p in image.pixels {
        histogram[p as usize] += 1;
    }
    let percentile = |fraction: f32| {
        let target = (image.pixels.len() as f32 * fraction) as usize;
        let mut seen = 0;
        (0..256)
            .find(|&v| {
                seen += histogram[v];
                seen > target
            })
            .unwrap_or(255) as f32
    };
    // Most pixels of a page are background; text can be far below 2%.
    let background = percentile(0.5);
    let dark_page = background < 128.0;
    let extreme = if dark_page {
        percentile(0.998)
    } else {
        percentile(0.002)
    };
    let range = (extreme - background).abs().max(24.0);
    image
        .pixels
        .iter()
        .map(|&p| {
            let d = if dark_page {
                f32::from(p) - background
            } else {
                background - f32::from(p)
            };
            (d / range).clamp(0.0, 1.0)
        })
        .collect()
}

/// Runs of rows that contain ink, merging the small gaps inside characters.
fn bands(profile: &[bool]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (y, &on) in profile.iter().enumerate() {
        if on {
            match runs.last_mut() {
                Some(run) if run.1 == y => run.1 = y + 1,
                _ => runs.push((y, y + 1)),
            }
        }
    }
    let tallest = runs.iter().map(|r| r.1 - r.0).max().unwrap_or(0);
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for run in runs {
        match merged.last_mut() {
            // A thin piece right next to a line (the top stroke of 二 or 三).
            Some(last)
                if run.0 - last.1 <= tallest / 6
                    && (last.1 - last.0).min(run.1 - run.0) * 2 < tallest =>
            {
                last.1 = run.1;
            }
            _ => merged.push(run),
        }
    }
    // Rules and speckles are much thinner than text.
    merged.retain(|r| r.1 - r.0 >= 8 && (r.1 - r.0) * 3 >= tallest);
    merged
}

fn sample(ink: &[f32], width: usize, height: usize, x: f32, y: f32) -> f32 {
    let at = |x: isize, y: isize| {
        if x < 0 || y < 0 || x >= width as isize || y >= height as isize {
            0.0
        } else {
            ink[y as usize * width + x as usize]
        }
    };
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as isize, y0 as isize);
    at(x0, y0) * (1.0 - fx) * (1.0 - fy)
        + at(x0 + 1, y0) * fx * (1.0 - fy)
        + at(x0, y0 + 1) * (1.0 - fx) * fy
        + at(x0 + 1, y0 + 1) * fx * fy
}

/// Split a page into text lines, top to bottom.
pub(crate) fn lines(image: Gray) -> Vec<Line> {
    let (width, height) = (image.width, image.height);
    if width == 0 || height == 0 || image.pixels.len() != width * height {
        return Vec::new();
    }
    let ink = ink(image);
    let profile: Vec<bool> = ink
        .chunks_exact(width)
        .map(|row| row.iter().filter(|&&v| v > 0.5).count() >= 1)
        .collect();
    let mut out = Vec::new();
    for (top, bottom) in bands(&profile) {
        let columns: Vec<usize> = (0..width)
            .filter(|&x| (top..bottom).any(|y| ink[y * width + x] > 0.5))
            .collect();
        let (Some(&left), Some(&right)) = (columns.first(), columns.last()) else {
            continue;
        };
        let h = (bottom - top) as f32;
        let pad = (h * 0.12).round();
        let (x0, y0) = (left as f32 - pad, top as f32 - pad);
        let (w, h) = ((right + 1 - left) as f32 + 2.0 * pad, h + 2.0 * pad);
        let scale = h / HEIGHT as f32;
        let out_width = ((w / scale).round() as usize).clamp(16, 4096);
        // Average several samples per output pixel when shrinking.
        let n = (scale.ceil() as usize).clamp(1, 4);
        let mut data = vec![0.0; HEIGHT * out_width];
        for (i, v) in data.iter_mut().enumerate() {
            let (dx, dy) = ((i % out_width) as f32, (i / out_width) as f32);
            let mut sum = 0.0;
            for sy in 0..n {
                for sx in 0..n {
                    let x = x0 + (dx + (sx as f32 + 0.5) / n as f32) * scale - 0.5;
                    let y = y0 + (dy + (sy as f32 + 0.5) / n as f32) * scale - 0.5;
                    sum += sample(&ink, width, height, x, y);
                }
            }
            *v = sum / (n * n) as f32;
        }
        out.push(Line {
            width: out_width,
            data,
        });
    }
    out
}
