//! `nn.bin` export and import, and the trainer's own float state files.

use crate::data::{KINGS, PIECES};
use crate::model::{FT_MAX, HIDDEN, Net, ROWS, Tensor};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const VERSION: u32 = 0x7AF3_2F16;
const STATE_MAGIC: &[u8; 8] = b"SKHKPST1";

/// Hashes of the transformer, the dense layers and the file, which depend on
/// the transformer width. The same formula as `sekirei_core::halfkp`, whose
/// constants cover only the width it is built for.
const fn hashes(half: u32) -> (u32, u32, u32) {
    const fn layer(previous: u32) -> u32 {
        0x538D_24C7u32
            .wrapping_add(0xCC03_DAE4u32.wrapping_add(HIDDEN as u32) ^ previous.rotate_right(1))
    }
    let transformer = (0x5D69_D5B9 ^ 1) ^ (2 * half);
    let hidden2 = layer(layer(0xEC42_E90D ^ (2 * half)));
    let network = (0xCC03_DAE4u32 + 1) ^ hidden2.rotate_right(1);
    (transformer, network, transformer ^ network)
}

/// Writes through a sibling file, so an interrupted run leaves the old file.
fn write_atomic(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> std::io::Result<()>,
) -> Result<(), String> {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".tmp-{}", std::process::id()));
    let temporary = PathBuf::from(name);
    let result = (|| {
        let mut output = BufWriter::new(File::create(&temporary)?);
        write(&mut output)?;
        output.into_inner()?.sync_all()?;
        std::fs::rename(&temporary, path)
    })();
    result.map_err(|e| {
        let _ = std::fs::remove_file(&temporary);
        format!("{}: {e}", path.display())
    })
}

fn rounded(value: f64, limit: f64) -> f64 {
    value.round_ties_even().clamp(-limit, limit)
}

/// The integer file the engine reads.
fn encode<const H: usize>(net: &Net<H>, note: &str) -> Vec<u8> {
    let (transformer, network, file) = hashes(H as u32);
    let architecture = format!("Sekirei HalfKP {H}x2-32-32 own training ({note})");
    let mut out = Vec::with_capacity(ROWS * H * 2 + 64 * H + 4096);
    let word = |out: &mut Vec<u8>, value: u32| out.extend(value.to_le_bytes());
    word(&mut out, VERSION);
    word(&mut out, file);
    word(&mut out, architecture.len() as u32);
    out.extend(architecture.as_bytes());
    word(&mut out, transformer);
    for &value in &net.bias.value {
        out.extend((rounded(f64::from(value) * 127.0, 32767.0) as i16).to_le_bytes());
    }
    let bound = f64::from(FT_MAX);
    for king in 0..KINGS {
        for piece in 0..PIECES {
            let row = (piece * KINGS + king) * H;
            for i in 0..H {
                let shared = net.shared.as_ref().map_or(0.0, |s| s.value[piece * H + i]);
                let value = f64::from(net.transformer.value[row + i]) + f64::from(shared);
                let value = rounded(value.clamp(-bound, bound) * 127.0, 32767.0);
                out.extend((value as i16).to_le_bytes());
            }
        }
    }
    word(&mut out, network);
    for (weight, bias) in [
        (&net.hidden1, &net.hidden1_bias),
        (&net.hidden2, &net.hidden2_bias),
    ] {
        for &value in &bias.value {
            // The engine floors `sum >> 6`; 32 makes it round to nearest.
            let value = rounded(f64::from(value) * 64.0 * 127.0 + 32.0, 2_147_483_647.0);
            out.extend((value as i32).to_le_bytes());
        }
        out.extend(
            weight
                .value
                .iter()
                .map(|&value| rounded(f64::from(value) * 64.0, 127.0) as i8 as u8),
        );
    }
    let scale = f64::from(net.fv_scale);
    let bias = rounded(f64::from(net.output_bias.value[0]) * scale, 2_147_483_647.0);
    out.extend((bias as i32).to_le_bytes());
    out.extend(
        net.output
            .value
            .iter()
            .map(|&value| rounded(f64::from(value) * scale / 127.0, 127.0) as i8 as u8),
    );
    out
}

pub fn export<const H: usize>(net: &Net<H>, path: &Path, note: &str) -> Result<(), String> {
    write_atomic(path, |output| output.write_all(&encode(net, note)))
}

/// Starts from an integer file. The optimizer starts fresh, and every value
/// must come back unchanged when exported again.
pub fn load_bin<const H: usize>(net: &mut Net<H>, path: &Path) -> Result<(), String> {
    let error = |message: &str| format!("{}: {message}", path.display());
    let bytes = std::fs::read(path).map_err(|e| error(&e.to_string()))?;
    let word = |at: usize| {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let (transformer, network, file) = hashes(H as u32);
    if word(0) != Some(VERSION) || word(4) != Some(file) {
        return Err(error("unsupported HalfKP version or file hash"));
    }
    let length = word(8).unwrap_or(0) as usize;
    let start = 12 + length;
    let network_at = start + 4 + 2 * H + ROWS * H * 2;
    let end = network_at + 4 + 2 * 4 * HIDDEN + HIDDEN * 2 * H + HIDDEN * HIDDEN + 4 + HIDDEN;
    if length > 4096 || bytes.len() != end {
        return Err(error("HalfKP length mismatch"));
    }
    if word(start) != Some(transformer) || word(network_at) != Some(network) {
        return Err(error("unsupported HalfKP section hash"));
    }

    let mut at = start + 4;
    let mut short = || {
        at += 2;
        f64::from(i16::from_le_bytes([bytes[at - 2], bytes[at - 1]]))
    };
    for value in &mut net.bias.value {
        *value = (short() / 127.0) as f32;
    }
    for king in 0..KINGS {
        for piece in 0..PIECES {
            let row = (piece * KINGS + king) * H;
            for value in &mut net.transformer.value[row..row + H] {
                *value = (short() / 127.0) as f32;
            }
        }
    }
    if let Some(shared) = &mut net.shared {
        shared.value.fill(0.0);
    }
    let scale = f64::from(net.fv_scale);
    let mut at = network_at + 4;
    for (weight, bias, weight_scale, bias_scale, shift) in [
        (&mut net.hidden1, &mut net.hidden1_bias, 64.0, 8128.0, 32.0),
        (&mut net.hidden2, &mut net.hidden2_bias, 64.0, 8128.0, 32.0),
        (
            &mut net.output,
            &mut net.output_bias,
            scale / 127.0,
            scale,
            0.0,
        ),
    ] {
        for value in &mut bias.value {
            let raw = word(at).unwrap_or(0) as i32;
            *value = ((f64::from(raw) - shift) / bias_scale) as f32;
            at += 4;
        }
        for value in &mut weight.value {
            *value = (f64::from(bytes[at] as i8) / weight_scale) as f32;
            at += 1;
        }
    }
    let again = encode(net, "");
    if again[again.len() - (end - start)..] != bytes[start..] {
        return Err(error(
            "HalfKP parameters would be changed by the trainer's limits",
        ));
    }
    Ok(())
}

fn write_floats(output: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    let mut buffer = Vec::with_capacity(4 * 16384);
    for chunk in values.chunks(16384) {
        buffer.clear();
        buffer.extend(chunk.iter().flat_map(|value| value.to_le_bytes()));
        output.write_all(&buffer)?;
    }
    Ok(())
}

fn read_floats(input: &mut impl Read, values: &mut [f32]) -> std::io::Result<()> {
    let mut buffer = vec![0u8; 4 * 16384];
    for chunk in values.chunks_mut(16384) {
        let bytes = &mut buffer[..4 * chunk.len()];
        input.read_exact(bytes)?;
        for (value, b) in chunk.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*b);
        }
    }
    Ok(())
}

/// Writes the float network, with the optimizer's state when `run` describes
/// a run to resume.
pub fn save_state<const H: usize>(
    net: &Net<H>,
    run: Option<&Value>,
    path: &Path,
) -> Result<(), String> {
    let header = json!({
        "half": H,
        "fv_scale": net.fv_scale,
        "factorized": net.shared.is_some(),
        "run": run,
    })
    .to_string();
    write_atomic(path, |output| {
        output.write_all(STATE_MAGIC)?;
        output.write_all(&(header.len() as u32).to_le_bytes())?;
        output.write_all(header.as_bytes())?;
        for (_, tensor) in net.tensors() {
            write_floats(output, &tensor.value)?;
        }
        if run.is_some() {
            for (_, tensor) in net.tensors() {
                write_floats(output, &tensor.mean)?;
                write_floats(output, &tensor.square)?;
            }
            for used in &net.last_used {
                output.write_all(&used.to_le_bytes())?;
            }
        }
        Ok(())
    })
}

/// The header of a state file, and the reader placed after it.
fn open_state(path: &Path) -> Result<(Value, BufReader<File>), String> {
    let error = |e: String| format!("{}: {e}", path.display());
    let mut input = BufReader::new(File::open(path).map_err(|e| error(e.to_string()))?);
    let mut start = [0u8; 12];
    input
        .read_exact(&mut start)
        .map_err(|e| error(e.to_string()))?;
    let length = u32::from_le_bytes([start[8], start[9], start[10], start[11]]);
    if &start[..8] != STATE_MAGIC || length > 1 << 20 {
        return Err(error("not a train-halfkp state file".to_owned()));
    }
    let mut header = vec![0; length as usize];
    input
        .read_exact(&mut header)
        .map_err(|e| error(e.to_string()))?;
    let header = serde_json::from_slice(&header).map_err(|e| error(e.to_string()))?;
    Ok((header, input))
}

/// The run description of a checkpoint, without reading its tensors.
pub fn read_run(path: &Path) -> Result<Value, String> {
    Ok(open_state(path)?.0["run"].take())
}

/// Loads a state file. With `optimizer`, the moments too. A factorized state
/// is folded into a plain network.
pub fn load_state<const H: usize>(
    net: &mut Net<H>,
    path: &Path,
    optimizer: bool,
) -> Result<(), String> {
    let (header, mut input) = open_state(path)?;
    let error = |e: &str| format!("{}: {e}", path.display());
    if header["half"] != json!(H) {
        return Err(error("the state has another transformer width"));
    }
    if optimizer && header["run"].is_null() {
        return Err(error("the state has no optimizer to resume"));
    }
    let wanted = net.shared.take();
    if header["factorized"] == json!(true) {
        net.shared = Some(Tensor {
            value: vec![0.0; PIECES * H],
            mean: vec![0.0; PIECES * H],
            square: vec![0.0; PIECES * H],
        });
    }
    let io = |e: std::io::Error| error(&e.to_string());
    for tensor in net.tensors_mut() {
        read_floats(&mut input, &mut tensor.value).map_err(io)?;
    }
    if optimizer {
        for tensor in net.tensors_mut() {
            read_floats(&mut input, &mut tensor.mean).map_err(io)?;
            read_floats(&mut input, &mut tensor.square).map_err(io)?;
        }
        for used in &mut net.last_used {
            let mut word = [0; 4];
            input.read_exact(&mut word).map_err(io)?;
            *used = u32::from_le_bytes(word);
        }
    }
    match (wanted, net.shared.take()) {
        (None, Some(shared)) => {
            for (row, values) in net
                .transformer
                .value
                .as_chunks_mut::<H>()
                .0
                .iter_mut()
                .enumerate()
            {
                let shared = &shared.value[row / KINGS * H..][..H];
                for (value, shared) in values.iter_mut().zip(shared) {
                    *value = (*value + shared).clamp(-FT_MAX, FT_MAX);
                }
            }
        }
        (Some(mut zero), None) => {
            zero.value.fill(0.0);
            net.shared = Some(zero);
        }
        (_, shared) => net.shared = shared,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Sample;
    use sekirei_core::halfkp;

    fn network() -> Net<256> {
        let mut net = Net::random(24, true, 3);
        let shared = net.shared.as_mut().unwrap();
        for (i, value) in shared.value.iter_mut().enumerate() {
            *value = (i % 7) as f32 * 0.01;
        }
        net
    }

    #[test]
    fn hashes_match_the_engine() {
        assert_eq!(
            hashes(256),
            (
                halfkp::TRANSFORMER_HASH,
                halfkp::NETWORK_HASH,
                halfkp::FILE_HASH
            )
        );
        assert_ne!(hashes(512).2, hashes(256).2);
    }

    #[test]
    fn the_engine_evaluates_the_exported_network_like_the_trainer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nn.bin");
        let net = network();
        export(&net, &path, "test").unwrap();
        let engine = halfkp::read_network(&path).unwrap();
        let sample = Sample {
            rows: std::array::from_fn(|side| {
                std::array::from_fn(|slot| ((slot * 2971 + side * 577) % ROWS) as u32)
            }),
            score: 0.0,
            result: 0.0,
        };
        let bytes = std::fs::read(&path).unwrap();
        let start = 16 + bytes[8] as usize;
        let short = |i: usize| i16::from_le_bytes([bytes[start + 2 * i], bytes[start + 2 * i + 1]]);
        let accumulators: [[i16; 256]; 2] = std::array::from_fn(|side| {
            let mut sum: [i16; 256] = std::array::from_fn(short);
            for &row in &sample.rows[side] {
                let (piece, king) = (row as usize / KINGS, row as usize % KINGS);
                let at = (1 + king * PIECES + piece) * 256;
                for (i, sum) in sum.iter_mut().enumerate() {
                    *sum += short(at + i);
                }
            }
            sum
        });
        let expected = engine.forward(&accumulators[0], &accumulators[1]);
        let predicted = net.predict(&[sample])[0] * 24.0;
        // The engine rounds a half up and the trainer to even.
        assert!(
            (predicted - expected as f32).abs() <= 130.0,
            "{predicted} {expected}"
        );
    }

    #[test]
    fn integer_files_survive_a_warm_start_and_bad_ones_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nn.bin");
        export(&network(), &path, "first").unwrap();
        let mut loaded = Net::<256>::random(24, false, 9);
        load_bin(&mut loaded, &path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(encode(&loaded, "first"), bytes);

        let mut wide = Net::<512>::random(24, false, 9);
        assert!(
            load_bin(&mut wide, &path)
                .unwrap_err()
                .contains("file hash")
        );
        for (change, message) in [(bytes.len() - 1, "length"), (bytes.len() - 2, "limits")] {
            let mut broken = bytes.clone();
            if message == "length" {
                broken.truncate(change);
            } else {
                broken[change] = 0x80;
            }
            std::fs::write(&path, broken).unwrap();
            assert!(load_bin(&mut loaded, &path).unwrap_err().contains(message));
        }
    }

    #[test]
    fn states_round_trip_and_fold_into_a_plain_network() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state");
        let mut net = network();
        net.last_used[5] = 7;
        net.output.mean[3] = 0.5;
        let run = json!({"step": 7});
        save_state(&net, Some(&run), &path).unwrap();
        assert_eq!(read_run(&path).unwrap(), run);
        let mut same = Net::<256>::random(24, true, 1);
        load_state(&mut same, &path, true).unwrap();
        assert_eq!(same.last_used, net.last_used);
        for ((_, a), (_, b)) in same.tensors().into_iter().zip(net.tensors()) {
            assert_eq!(
                (&a.value, &a.mean, &a.square),
                (&b.value, &b.mean, &b.square)
            );
        }
        let mut plain = Net::<256>::random(24, false, 1);
        load_state(&mut plain, &path, false).unwrap();
        assert!(plain.shared.is_none());
        assert_eq!(
            plain.transformer.value[81 * 256],
            net.transformer.value[81 * 256] + 0.04
        );

        save_state(&plain, None, &path).unwrap();
        load_state(&mut same, &path, false).unwrap();
        assert!(same.shared.unwrap().value.iter().all(|&value| value == 0.0));
        assert!(load_state(&mut plain, &path, true).is_err());
        assert!(load_state(&mut Net::<512>::random(24, false, 1), &path, false).is_err());
    }
}
