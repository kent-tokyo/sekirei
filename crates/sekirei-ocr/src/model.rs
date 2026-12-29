//! The bundled line recognizer: a small convolutional network with a CTC
//! output. Layer order and shapes match `scripts/ocr/train.py`.

/// Height of a line image given to the network.
pub(crate) const HEIGHT: usize = 32;

/// A `channels x height x width` feature map.
struct Map {
    c: usize,
    h: usize,
    w: usize,
    data: Vec<f32>,
}

struct Conv {
    out: usize,
    input: usize,
    kh: usize,
    kw: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Conv {
    /// Convolution with the given zero padding and horizontal dilation.
    fn apply(&self, x: &Map, pad_h: usize, pad_w: usize, dilation: usize) -> Map {
        debug_assert_eq!(x.c, self.input);
        let h = x.h + 2 * pad_h + 1 - self.kh;
        let w = x.w + 2 * pad_w - dilation * (self.kw - 1);
        let mut data = vec![0.0f32; self.out * h * w];
        for (o, plane) in data.chunks_exact_mut(h * w).enumerate() {
            plane.fill(self.bias[o]);
            for i in 0..self.input {
                let source = &x.data[i * x.h * x.w..(i + 1) * x.h * x.w];
                for ky in 0..self.kh {
                    for kx in 0..self.kw {
                        let k = self.weight[((o * self.input + i) * self.kh + ky) * self.kw + kx];
                        // Columns of the output whose input column exists.
                        let shift = (kx * dilation) as isize - pad_w as isize;
                        let first = (-shift).max(0) as usize;
                        let last = ((x.w as isize - shift).max(0) as usize).min(w);
                        for y in 0..h {
                            let sy = (y + ky) as isize - pad_h as isize;
                            if sy < 0 || sy >= x.h as isize || first >= last {
                                continue;
                            }
                            let start = sy as usize * x.w + (first as isize + shift) as usize;
                            let src = &source[start..start + (last - first)];
                            let dst = &mut plane[y * w + first..y * w + last];
                            for (d, s) in dst.iter_mut().zip(src) {
                                *d += k * s;
                            }
                        }
                    }
                }
            }
        }
        Map {
            c: self.out,
            h,
            w,
            data,
        }
    }
}

fn relu(mut x: Map) -> Map {
    for v in &mut x.data {
        *v = v.max(0.0);
    }
    x
}

fn pool(x: &Map, ph: usize, pw: usize) -> Map {
    let (h, w) = (x.h / ph, x.w / pw);
    let mut data = vec![f32::MIN; x.c * h * w];
    for c in 0..x.c {
        for y in 0..h * ph {
            for i in 0..w * pw {
                let v = x.data[(c * x.h + y) * x.w + i];
                let d = &mut data[(c * h + y / ph) * w + i / pw];
                *d = d.max(v);
            }
        }
    }
    Map { c: x.c, h, w, data }
}

/// Per-frame log probabilities: `frames x classes`. Class 0 is the CTC blank.
pub(crate) struct LogProbs {
    pub frames: usize,
    pub classes: usize,
    pub data: Vec<f32>,
}

impl LogProbs {
    pub fn row(&self, t: usize) -> &[f32] {
        &self.data[t * self.classes..(t + 1) * self.classes]
    }
}

/// The recognizer loaded from a weight file.
pub(crate) struct Model {
    /// Class `i + 1` is `charset[i]`.
    pub charset: Vec<char>,
    layers: Vec<Conv>,
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }

    fn u32(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
    }

    fn tensor(&mut self) -> Option<(Vec<usize>, Vec<f32>)> {
        let n = self.u32()?;
        let shape = (0..n).map(|_| self.u32()).collect::<Option<Vec<_>>>()?;
        let len = shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
        let bytes = self.take(len.checked_mul(2)?)?;
        let values = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| half(u16::from_le_bytes(b)))
            .collect();
        Some((shape, values))
    }
}

/// IEEE 754 half precision to `f32`.
fn half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let fraction = f32::from(bits & 0x3ff);
    match exponent {
        0 => sign * fraction * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1024.0 + fraction) * 2f32.powi(exponent - 25),
    }
}

impl Model {
    /// The weights shipped with the crate (see `model/README.md`).
    pub fn bundled() -> Self {
        Self::parse(include_bytes!("../model/kifu-line-v1.bin")).expect("bundled weights are valid")
    }

    fn parse(bytes: &[u8]) -> Option<Self> {
        let mut r = Reader(bytes);
        if r.take(6)? != b"SOCR1\0" {
            return None;
        }
        let len = r.u32()?;
        let charset: Vec<char> = std::str::from_utf8(r.take(len)?).ok()?.chars().collect();
        let mut layers = Vec::new();
        while !r.0.is_empty() {
            let (shape, weight) = r.tensor()?;
            let (_, bias) = r.tensor()?;
            let (out, input, kh, kw) = match shape[..] {
                [o, i, k] => (o, i, 1, k),
                [o, i, kh, kw] => (o, i, kh, kw),
                _ => return None,
            };
            if bias.len() != out {
                return None;
            }
            layers.push(Conv {
                out,
                input,
                kh,
                kw,
                weight,
                bias,
            });
        }
        (layers.len() == 9 && layers[8].out == charset.len() + 1)
            .then_some(Self { charset, layers })
    }

    /// Run the network on a `HEIGHT x width` image (background 0, ink 1).
    pub fn infer(&self, image: &[f32], width: usize) -> LogProbs {
        let width4 = width.div_ceil(4) * 4;
        let mut data = vec![0.0; HEIGHT * width4];
        for y in 0..HEIGHT {
            data[y * width4..y * width4 + width]
                .copy_from_slice(&image[y * width..(y + 1) * width]);
        }
        let l = &self.layers;
        let x = Map {
            c: 1,
            h: HEIGHT,
            w: width4,
            data,
        };
        let x = pool(&relu(l[0].apply(&x, 1, 1, 1)), 2, 2);
        let x = pool(&relu(l[1].apply(&x, 1, 1, 1)), 2, 2);
        let x = pool(&relu(l[2].apply(&x, 1, 1, 1)), 2, 1);
        let x = pool(&relu(l[3].apply(&x, 1, 1, 1)), 2, 1);
        let mut x = relu(l[4].apply(&x, 0, 0, 1));
        for (layer, dilation) in l[5..8].iter().zip([1, 2, 4]) {
            let y = relu(layer.apply(&x, 0, 2 * dilation, dilation));
            for (a, b) in x.data.iter_mut().zip(y.data) {
                *a += b;
            }
        }
        let out = l[8].apply(&x, 0, 0, 1);

        let (classes, frames) = (out.c, out.w);
        let mut probs = vec![0.0; frames * classes];
        for t in 0..frames {
            let row = &mut probs[t * classes..(t + 1) * classes];
            for (c, v) in row.iter_mut().enumerate() {
                *v = out.data[c * frames + t];
            }
            let max = row.iter().copied().fold(f32::MIN, f32::max);
            let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
            for v in row {
                *v -= max + sum.ln();
            }
        }
        LogProbs {
            frames,
            classes,
            data: probs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_values() {
        assert_eq!(half(0x3c00), 1.0);
        assert_eq!(half(0xc000), -2.0);
        assert_eq!(half(0x0001), 2f32.powi(-24));
        assert_eq!(half(0x7c00), f32::INFINITY);
    }

    /// A file with one `[1, 1, 1]` or five-dimensional tensor and its bias.
    fn weights(shape: &[u32], bias: u32) -> Vec<u8> {
        let mut bytes = b"SOCR1\0".to_vec();
        bytes.extend(1u32.to_le_bytes());
        bytes.push(b'a');
        for shape in [shape, &[bias]] {
            bytes.extend((shape.len() as u32).to_le_bytes());
            shape.iter().for_each(|d| bytes.extend(d.to_le_bytes()));
            bytes.extend(vec![0; 2 * shape.iter().product::<u32>() as usize]);
        }
        bytes
    }

    #[test]
    fn damaged_weight_files_are_rejected() {
        assert!(Model::parse(b"not weights").is_none());
        assert!(Model::parse(&weights(&[1, 1, 1], 2)).is_none());
        assert!(Model::parse(&weights(&[1, 1, 1, 1, 1], 1)).is_none());
        // Well formed, but not the network's nine layers.
        assert!(Model::parse(&weights(&[1, 1, 1], 1)).is_none());
    }
}
