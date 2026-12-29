//! JavaScript API (feature `web`).

use wasm_bindgen::prelude::*;

/// The moves read from an image.
#[wasm_bindgen(getter_with_clone)]
pub struct Reading {
    /// KIF of the moves read, for an even game.
    pub kif: String,
    /// Numbers (from 1) of the moves to check against the image.
    pub doubtful: Vec<u32>,
    /// Text that stopped the reading, if any.
    #[wasm_bindgen(js_name = stoppedAt)]
    pub stopped_at: Option<String>,
}

/// Read an even game from `width * height` RGBA pixels, as a canvas gives them.
#[wasm_bindgen(js_name = readKifu)]
pub fn read_kifu(rgba: &[u8], width: usize, height: usize) -> Result<Reading, JsError> {
    if width.checked_mul(height).and_then(|n| n.checked_mul(4)) != Some(rgba.len()) {
        return Err(JsError::new("image size does not match its pixels"));
    }
    let pixels: Vec<u8> = rgba
        .chunks_exact(4)
        .map(|p| {
            let luma =
                (299 * u32::from(p[0]) + 587 * u32::from(p[1]) + 114 * u32::from(p[2])) / 1000;
            let alpha = u32::from(p[3]);
            ((luma * alpha + 255 * (255 - alpha)) / 255) as u8
        })
        .collect();
    let image = crate::Gray {
        width,
        height,
        pixels: &pixels,
    };
    let record = crate::Reader::new()
        .read(image, crate::START_SFEN)
        .map_err(|e| JsError::new(&e))?;
    Ok(Reading {
        kif: record.to_kif().unwrap_or_default(),
        doubtful: (1..)
            .zip(&record.moves)
            .filter(|(_, m)| m.doubtful)
            .map(|(n, _)| n)
            .collect(),
        stopped_at: record.stopped_at,
    })
}
