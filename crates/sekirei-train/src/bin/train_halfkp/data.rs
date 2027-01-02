//! `halfkp_pack` records read by position, without loading the files.

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use rayon::prelude::*;

pub const KINGS: usize = 81;
pub const PIECES: usize = 1548;
pub const SLOTS: usize = 38;
/// Piece features below this are pieces in hand.
const HAND_FEATURES: usize = 90;
/// The row id of an unused slot.
pub const PAD: u32 = u32::MAX;

const COMPACT_MAGIC: &[u8; 8] = b"SKHKP82\x01";
const BITPACKED_MAGIC: &[u8; 8] = b"SKHKP59\x01";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Layout {
    Full,
    Compact,
    Bitpacked,
}

impl Layout {
    const fn bytes(self) -> usize {
        match self {
            Self::Full => 158,
            Self::Compact => 82,
            Self::Bitpacked => 59,
        }
    }

    /// The layout and the header length.
    fn detect(prefix: &[u8], path: &Path) -> Result<(Self, u64), String> {
        if prefix == COMPACT_MAGIC {
            Ok((Self::Compact, 8))
        } else if prefix == BITPACKED_MAGIC {
            Ok((Self::Bitpacked, 8))
        } else if prefix.starts_with(&COMPACT_MAGIC[..7])
            || prefix.starts_with(&BITPACKED_MAGIC[..7])
        {
            Err(format!(
                "invalid or unsupported compact dataset header: {}",
                path.display()
            ))
        } else {
            Ok((Self::Full, 0))
        }
    }
}

enum Source {
    File(File),
    Memory(Vec<u8>),
}

struct Part {
    source: Source,
    layout: Layout,
    offset: u64,
    path: PathBuf,
}

#[cfg(unix)]
fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buffer, offset)
}

#[cfg(windows)]
fn read_at(file: &File, mut buffer: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buffer.is_empty() {
        let count = std::os::windows::fs::FileExt::seek_read(file, buffer, offset)?;
        if count == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        buffer = &mut buffer[count..];
        offset += count as u64;
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_at(_: &File, _: &mut [u8], _: u64) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// Several record files seen as one array.
pub struct Dataset {
    parts: Vec<Part>,
    /// Number of records before each part, then the total.
    starts: Vec<u64>,
    /// SHA-256 of each (decoded) file, when requested.
    pub digests: Vec<String>,
    /// Bytes held in memory for compressed files.
    pub decoded_bytes: u64,
}

/// One position. The rows are `piece * 81 + king`, or [`PAD`].
#[derive(Clone)]
pub struct Sample {
    pub rows: [[u32; SLOTS]; 2],
    pub score: f32,
    pub result: f32,
}

impl Dataset {
    pub fn open(
        paths: &[PathBuf],
        digest: bool,
        mut compressed_limit: Option<u64>,
    ) -> Result<Self, String> {
        let mut dataset = Self {
            parts: Vec::new(),
            starts: vec![0],
            digests: Vec::new(),
            decoded_bytes: 0,
        };
        for path in paths {
            let error = |e: std::io::Error| format!("{}: {e}", path.display());
            let mut file = File::open(path).map_err(error)?;
            let (source, size) = if path.extension().is_some_and(|e| e == "zst") {
                let limit = compressed_limit
                    .ok_or("compressed datasets require --compressed-data-limit-mib")?;
                let bytes = decompress(file, limit, path)?;
                compressed_limit = Some(limit - bytes.len() as u64);
                dataset.decoded_bytes += bytes.len() as u64;
                if digest {
                    dataset.digests.push(hex(&Sha256::digest(&bytes)));
                }
                let size = bytes.len() as u64;
                (Source::Memory(bytes), size)
            } else {
                if digest {
                    let mut hash = Sha256::new();
                    std::io::copy(&mut file, &mut hash).map_err(error)?;
                    dataset.digests.push(hex(&hash.finalize()));
                    file.seek(SeekFrom::Start(0)).map_err(error)?;
                }
                let size = file.metadata().map_err(error)?.len();
                (Source::File(file), size)
            };
            let mut prefix = Vec::new();
            match &source {
                Source::File(file) => {
                    file.take(8).read_to_end(&mut prefix).map_err(error)?;
                }
                Source::Memory(bytes) => prefix.extend(bytes.iter().take(8)),
            }
            let (layout, offset) = Layout::detect(&prefix, path)?;
            let bytes = layout.bytes() as u64;
            if !(size - offset).is_multiple_of(bytes) {
                return Err(format!(
                    "dataset payload size is not a multiple of {bytes} bytes: {}",
                    path.display()
                ));
            }
            let count = (size - offset) / bytes;
            if count > 0 {
                dataset.starts.push(dataset.len() + count);
                dataset.parts.push(Part {
                    source,
                    layout,
                    offset,
                    path: path.clone(),
                });
            }
        }
        if dataset.len() == 0 {
            return Err("dataset contains no records".to_owned());
        }
        Ok(dataset)
    }

    pub fn len(&self) -> u64 {
        self.starts[self.starts.len() - 1]
    }

    /// Reads the records at `indices`; `mirror` flags positions to flip left
    /// to right (empty: none).
    pub fn read(&self, indices: &[u64], mirror: &[bool]) -> Result<Vec<Sample>, String> {
        indices
            .par_iter()
            .with_min_len(256)
            .enumerate()
            .map(|(i, &index)| self.sample(index, mirror.get(i) == Some(&true)))
            .collect()
    }

    fn sample(&self, index: u64, mirror: bool) -> Result<Sample, String> {
        let part_index = self.starts.partition_point(|&start| start <= index) - 1;
        let part = self
            .parts
            .get(part_index)
            .ok_or("record index out of range")?;
        let bytes = part.layout.bytes();
        let offset = part.offset + (index - self.starts[part_index]) * bytes as u64;
        let mut buffer = [0u8; 158];
        let record = &mut buffer[..bytes];
        match &part.source {
            Source::File(file) => read_at(file, record, offset)
                .map_err(|e| format!("{}: {e}", part.path.display()))?,
            Source::Memory(data) => {
                record.copy_from_slice(&data[offset as usize..offset as usize + bytes]);
            }
        }
        decode(record, part.layout, mirror)
            .map_err(|e| format!("{} record {index}: {e}", part.path.display()))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(feature = "positions-zstd")]
fn decompress(file: File, limit: u64, path: &Path) -> Result<Vec<u8>, String> {
    let error = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let decoder = ruzstd::decoding::StreamingDecoder::new(std::io::BufReader::new(file))
        .map_err(|e| error(&e))?;
    let mut bytes = Vec::new();
    decoder
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| error(&e))?;
    if bytes.len() as u64 > limit {
        return Err(error(&"decoded datasets exceed the memory limit"));
    }
    Ok(bytes)
}

#[cfg(not(feature = "positions-zstd"))]
fn decompress(_: File, _: u64, path: &Path) -> Result<Vec<u8>, String> {
    Err(format!(
        "{}: build with --features positions-zstd to read .zst files",
        path.display()
    ))
}

const fn mirror_square(square: usize) -> usize {
    (8 - square / 9) * 9 + square % 9
}

/// A piece feature seen from the other side, or `None` for an unused number.
fn opposite(piece: usize) -> Option<usize> {
    if piece >= HAND_FEATURES {
        let (group, square) = ((piece - HAND_FEATURES) / 81, (piece - HAND_FEATURES) % 81);
        return Some(HAND_FEATURES + (group ^ 1) * 81 + 80 - square);
    }
    // First feature of the friendly and the enemy count of each hand piece.
    [
        (1, 20),
        (39, 44),
        (49, 54),
        (59, 64),
        (69, 74),
        (79, 82),
        (85, 88),
    ]
    .into_iter()
    .find_map(|(friend, enemy)| {
        let counts = enemy - friend - 1;
        if (friend..friend + counts).contains(&piece) {
            Some(piece + enemy - friend)
        } else if (enemy..enemy + counts).contains(&piece) {
            Some(piece + friend - enemy)
        } else {
            None
        }
    })
}

fn decode(record: &[u8], layout: Layout, mirror: bool) -> Result<Sample, &'static str> {
    let word = |at: usize| usize::from(u16::from_le_bytes([record[at], record[at + 1]]));
    let mut pieces = [[PIECES; SLOTS]; 2];
    for (slot, piece) in pieces[0].iter_mut().enumerate() {
        *piece = match layout {
            Layout::Full | Layout::Compact => word(6 + 2 * slot),
            Layout::Bitpacked => {
                let bit = slot * 11;
                let at = 6 + bit / 8;
                let bytes = [
                    record[at],
                    record[at + 1],
                    record.get(at + 2).copied().unwrap_or(0),
                    0,
                ];
                (u32::from_le_bytes(bytes) >> (bit % 8)) as usize & 0x7ff
            }
        };
    }
    if layout == Layout::Full {
        for (slot, piece) in pieces[1].iter_mut().enumerate() {
            *piece = word(6 + 2 * (SLOTS + slot));
        }
    } else {
        if layout == Layout::Bitpacked && record[58] >> 2 != 0 {
            return Err("nonzero padding bits in bitpacked dataset");
        }
        for slot in 0..SLOTS {
            let piece = pieces[0][slot];
            if piece > PIECES {
                return Err("piece feature out of range in compact dataset");
            }
            if piece < PIECES {
                pieces[1][slot] =
                    opposite(piece).ok_or("unused piece feature in compact dataset")?;
            }
        }
    }
    let mut rows = [[PAD; SLOTS]; 2];
    for side in 0..2 {
        let mut king = usize::from(record[4 + side]);
        if king >= KINGS {
            return Err("king square out of range");
        }
        if mirror {
            king = mirror_square(king);
        }
        for slot in 0..SLOTS {
            let mut piece = pieces[side][slot];
            if piece >= PIECES {
                continue;
            }
            if mirror && piece >= HAND_FEATURES {
                let (block, square) = ((piece - HAND_FEATURES) / 81, (piece - HAND_FEATURES) % 81);
                piece = HAND_FEATURES + block * 81 + mirror_square(square);
            }
            rows[side][slot] = (piece * KINGS + king) as u32;
        }
    }
    Ok(Sample {
        rows,
        score: f32::from(i16::from_le_bytes([record[2], record[3]])),
        result: f32::from(record[1] as i8),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full record and its two compact forms, from the same two positions as
    /// the Python trainer's test.
    fn records() -> [Vec<u8>; 3] {
        let us: [[u16; 8]; 2] = [
            [1, 18, 20, 89, 90, 170, 171, 1547],
            [39, 47, 49, 88, 172, 569, 1359, 1467],
        ];
        let them: [[u16; 8]; 2] = [
            [20, 37, 1, 86, 251, 171, 170, 1386],
            [44, 42, 54, 85, 169, 420, 1250, 1466],
        ];
        let (mut full, mut compact, mut packed) =
            (Vec::new(), COMPACT_MAGIC.to_vec(), BITPACKED_MAGIC.to_vec());
        for i in 0..2 {
            let score = [343i16, -127][i].to_le_bytes();
            let head = [
                i as u8,
                [1, 255][i],
                score[0],
                score[1],
                [76, 12][i],
                [73, 17][i],
            ];
            let slots = |few: [u16; 8]| -> [u16; SLOTS] {
                std::array::from_fn(|s| few.get(s).copied().unwrap_or(PIECES as u16))
            };
            let bytes = |f: [u16; SLOTS]| f.into_iter().flat_map(u16::to_le_bytes);
            full.extend(head);
            full.extend(bytes(slots(us[i])));
            full.extend(bytes(slots(them[i])));
            compact.extend(head);
            compact.extend(bytes(slots(us[i])));
            packed.extend(head);
            let mut bits = [0u8; 53];
            for (slot, piece) in slots(us[i]).into_iter().enumerate() {
                for bit in 0..11 {
                    let at = slot * 11 + bit;
                    bits[at / 8] |= ((piece >> bit & 1) as u8) << (at % 8);
                }
            }
            packed.extend(bits);
        }
        [full, compact, packed]
    }

    fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn every_layout_gives_the_same_samples() {
        let dir = tempfile::tempdir().unwrap();
        let files: Vec<PathBuf> = ["full", "compact", "packed"]
            .iter()
            .zip(records())
            .map(|(name, bytes)| write(dir.path(), name, &bytes))
            .collect();
        let data = Dataset::open(&files, true, None).unwrap();
        assert_eq!((data.len(), data.digests.len()), (6, 3));
        let samples = data.read(&[0, 1, 2, 3, 4, 5], &[]).unwrap();
        for i in 2..6 {
            assert_eq!(samples[i].rows, samples[i % 2].rows);
            assert_eq!(samples[i].score, samples[i % 2].score);
        }
        assert_eq!((samples[1].score, samples[1].result), (-127.0, -1.0));
        assert_eq!(samples[0].rows[0][0], 81 + 76);
        assert_eq!(samples[0].rows[1][0], 20 * 81 + 73);
        assert_eq!(samples[0].rows[0][8], PAD);
        // King (8, 4) goes to file 0; hand pieces stay, board pieces move.
        let mirrored = data.read(&[0], &[true]).unwrap();
        assert_eq!(mirrored[0].rows[0][0], 81 + 4);
        assert_eq!(mirrored[0].rows[0][4], (90 + 72) * 81 + 4);
    }

    #[test]
    fn rejects_broken_files_and_records() {
        let dir = tempfile::tempdir().unwrap();
        let open = |bytes: &[u8]| Dataset::open(&[write(dir.path(), "x", bytes)], false, None);
        let error = |bytes: &[u8]| match open(bytes) {
            Err(error) => error,
            Ok(data) => data.read(&[0], &[]).err().unwrap(),
        };
        assert!(error(b"").contains("no records"));
        assert!(error(b"not-a-record").contains("multiple of 158"));
        assert!(error(b"SKHKP82\x02").contains("unsupported compact"));
        let [_, mut compact, mut packed] = records();
        compact[14] = 19;
        assert!(error(&compact).contains("unused piece feature"));
        packed[8 + 58] |= 4;
        assert!(error(&packed).contains("padding bits"));
        packed[8 + 4] = 81;
        packed[8 + 58] &= 3;
        assert!(error(&packed).contains("king square"));
        let zst = dir.path().join("x.zst");
        std::fs::write(&zst, b"").unwrap();
        assert!(
            Dataset::open(&[zst], false, None)
                .err()
                .unwrap()
                .contains("limit-mib")
        );
    }

    #[cfg(feature = "positions-zstd")]
    #[test]
    fn compressed_files_match_plain_ones_and_respect_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let [_, _, packed] = records();
        let plain = write(dir.path(), "p", &packed);
        let bytes = ruzstd::encoding::compress_to_vec(
            &packed[..],
            ruzstd::encoding::CompressionLevel::Fastest,
        );
        let zst = write(dir.path(), "p.zst", &bytes);
        let a = Dataset::open(&[plain], true, None).unwrap();
        let b = Dataset::open(std::slice::from_ref(&zst), true, Some(126)).unwrap();
        assert_eq!(a.digests, b.digests);
        assert_eq!(
            a.read(&[1], &[]).unwrap()[0].rows,
            b.read(&[1], &[]).unwrap()[0].rows
        );
        assert!(Dataset::open(&[zst], true, Some(125)).is_err());
    }
}
