//! Trains a `HalfKP` 256x2-32-32 network from `halfkp_pack` records on the CPU.
//!
//! A Rust port of `scripts/train_halfkp.py`: the same records in the same
//! order, loss, quantization-aware network, optimizer and learning-rate
//! schedule. Only the random initial weights and the state files differ.

mod data;
mod files;
mod model;
mod rng;

use data::Dataset;
use model::{Loss, Net};
use rayon::slice::ParallelSliceMut;
use rng::{AffinePermutation, Rng};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "\
Train a HalfKP network from halfkp_pack records and write it as nn.bin.

usage: train-halfkp --data FILE... --out NET.bin [options]

  --val-data FILE...     validation files split by game (preferred over --val)
  --val FRACTION         held-out fraction without --val-data [0.02]
  --epochs N [1]         --batch N [8192]       --lr RATE [5e-4]
  --lam WEIGHT           weight of the score against the game result [1.0]
  --scale CP             centipawns per logistic unit [600]
  --fv-scale N           output scale of the file, 1..128 [24]
  --half 256|512         transformer width [256]
  --fact                 add a king-independent row per piece while training
  --mirror               mirror a random half of the training positions
  --max-train N          use at most N training positions
  --init STATE           start from a file written by --save or --ckpt
  --init-bin NET.bin     start from an integer network (needs --fv-scale)
  --save STATE           write the float network after every epoch
  --ckpt STATE           write, and resume from, a full checkpoint
  --ckpt-every N [200]   --log-every N [100]
  --seed N [1]           --threads N [all]
  --compressed-data-limit-mib N   decoded size allowed for .zst inputs
                         (needs --features positions-zstd)";

#[derive(Clone, Debug)]
struct Args {
    data: Vec<PathBuf>,
    val_data: Vec<PathBuf>,
    out: PathBuf,
    init: Option<PathBuf>,
    init_bin: Option<PathBuf>,
    save: Option<PathBuf>,
    ckpt: Option<PathBuf>,
    val: f64,
    epochs: u64,
    batch: u64,
    lr: f64,
    lam: f64,
    scale: f64,
    fv_scale: u32,
    half: usize,
    fact: bool,
    mirror: bool,
    max_train: u64,
    ckpt_every: u64,
    log_every: u64,
    seed: u64,
    threads: usize,
    compressed_limit: Option<u64>,
}

fn parse(arguments: impl Iterator<Item = String>) -> Result<Args, String> {
    fn number<T: std::str::FromStr>(name: &str, value: Option<String>) -> Result<T, String> {
        value
            .as_deref()
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| format!("{name} needs a number"))
    }
    let mut args = Args {
        data: Vec::new(),
        val_data: Vec::new(),
        out: PathBuf::new(),
        init: None,
        init_bin: None,
        save: None,
        ckpt: None,
        val: 0.02,
        epochs: 1,
        batch: 8192,
        lr: 5e-4,
        lam: 1.0,
        scale: 600.0,
        fv_scale: 24,
        half: 256,
        fact: false,
        mirror: false,
        max_train: 0,
        ckpt_every: 200,
        log_every: 100,
        seed: 1,
        threads: 0,
        compressed_limit: None,
    };
    let mut explicit_scale = false;
    let mut arguments = arguments.peekable();
    while let Some(name) = arguments.next() {
        match name.as_str() {
            "--data" | "--val-data" => {
                let files = if name == "--data" {
                    &mut args.data
                } else {
                    &mut args.val_data
                };
                while let Some(file) = arguments.next_if(|value| !value.starts_with("--")) {
                    files.push(file.into());
                }
            }
            "--out" | "--init" | "--init-bin" | "--save" | "--ckpt" => {
                let path: PathBuf = arguments
                    .next()
                    .ok_or_else(|| format!("{name} needs a path"))?
                    .into();
                match name.as_str() {
                    "--out" => args.out = path,
                    "--init" => args.init = Some(path),
                    "--init-bin" => args.init_bin = Some(path),
                    "--save" => args.save = Some(path),
                    _ => args.ckpt = Some(path),
                }
            }
            "--fact" => args.fact = true,
            "--mirror" => args.mirror = true,
            "--val" => args.val = number(&name, arguments.next())?,
            "--epochs" => args.epochs = number(&name, arguments.next())?,
            "--batch" => args.batch = number(&name, arguments.next())?,
            "--lr" => args.lr = number(&name, arguments.next())?,
            "--lam" => args.lam = number(&name, arguments.next())?,
            "--scale" => args.scale = number(&name, arguments.next())?,
            "--fv-scale" => {
                args.fv_scale = number(&name, arguments.next())?;
                explicit_scale = true;
            }
            "--half" => args.half = number(&name, arguments.next())?,
            "--max-train" => args.max_train = number(&name, arguments.next())?,
            "--ckpt-every" => args.ckpt_every = number(&name, arguments.next())?,
            "--log-every" => args.log_every = number(&name, arguments.next())?,
            "--seed" => args.seed = number(&name, arguments.next())?,
            "--threads" => args.threads = number(&name, arguments.next())?,
            "--compressed-data-limit-mib" => {
                let mib: u64 = number(&name, arguments.next())?;
                args.compressed_limit = Some(mib << 20);
            }
            _ => return Err(format!("unknown option {name}; see --help")),
        }
    }
    let check = |ok: bool, message: &str| if ok { Ok(()) } else { Err(message.to_owned()) };
    check(!args.data.is_empty(), "--data is required")?;
    check(!args.out.as_os_str().is_empty(), "--out is required")?;
    check(
        args.batch > 0 && args.epochs > 0 && args.ckpt_every > 0 && args.log_every > 0,
        "--batch, --epochs, --ckpt-every and --log-every must be positive",
    )?;
    check(
        args.lr > 0.0 && args.lr.is_finite() && args.scale > 0.0 && args.scale.is_finite(),
        "--lr and --scale must be positive",
    )?;
    check(
        (0.0..=1.0).contains(&args.lam),
        "--lam must be between 0 and 1",
    )?;
    check(
        args.val > 0.0 && args.val < 1.0,
        "--val must be between 0 and 1",
    )?;
    check(
        (1..=128).contains(&args.fv_scale),
        "--fv-scale must be in 1..128",
    )?;
    check(
        args.half == 256 || args.half == 512,
        "--half must be 256 or 512",
    )?;
    check(
        args.init.is_none() || args.init_bin.is_none(),
        "--init and --init-bin are mutually exclusive",
    )?;
    check(
        args.init_bin.is_none() || explicit_scale,
        "--init-bin needs an explicit --fv-scale",
    )?;
    Ok(args)
}

/// Whether two paths name one file, through links too.
fn same_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    if let (Ok(a), Ok(b)) = (std::fs::metadata(a), std::fs::metadata(b)) {
        use std::os::unix::fs::MetadataExt;
        return (a.dev(), a.ino()) == (b.dev(), b.ino());
    }
    let resolve = |path: &Path| {
        let parent = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        std::fs::canonicalize(path).or_else(|_| {
            Ok::<_, std::io::Error>(
                std::fs::canonicalize(parent)?.join(path.file_name().unwrap_or_default()),
            )
        })
    };
    matches!((resolve(a), resolve(b)), (Ok(a), Ok(b)) if a == b)
}

/// Refuses an output that would overwrite an input or another output.
fn check_paths(args: &Args) -> Result<(), String> {
    let inputs: Vec<&PathBuf> = args
        .data
        .iter()
        .chain(&args.val_data)
        .chain(&args.init)
        .chain(&args.init_bin)
        .collect();
    let outputs: Vec<&PathBuf> = std::iter::once(&args.out)
        .chain(&args.save)
        .chain(&args.ckpt)
        .collect();
    for (i, output) in outputs.iter().enumerate() {
        let others = inputs.iter().chain(&outputs[i + 1..]);
        if let Some(other) = others.into_iter().find(|other| same_file(output, other)) {
            return Err(format!(
                "output {} is also {}",
                output.display(),
                other.display()
            ));
        }
    }
    Ok(())
}

/// A range of one fixed permutation of a data set.
struct Selection {
    order: AffinePermutation,
    start: u64,
    count: u64,
}

/// Cosine decay from `lr` to a twentieth of it.
fn learning_rate(lr: f64, step: u64, steps: u64) -> f64 {
    let low = lr * 0.05;
    let phase = std::f64::consts::PI * step as f64 / steps as f64;
    low + (lr - low) * (1.0 + phase.cos()) / 2.0
}

fn run<const H: usize>(args: &Args) -> Result<(), String> {
    let digest = args.ckpt.is_some();
    let train = Dataset::open(&args.data, digest, args.compressed_limit)?;
    let separate = if args.val_data.is_empty() {
        None
    } else {
        let left = args
            .compressed_limit
            .map(|limit| limit - train.decoded_bytes);
        Some(Dataset::open(&args.val_data, digest, left)?)
    };
    let validation = separate.as_ref().unwrap_or(&train);
    let select = |size, seed, start, count| Selection {
        order: AffinePermutation::new(size, seed),
        start,
        count,
    };
    let limit = |available: u64| match args.max_train {
        0 => available,
        most => most.min(available),
    };
    let (train_part, val_part) = if separate.is_some() {
        (
            select(train.len(), args.seed, 0, limit(train.len())),
            select(validation.len(), args.seed + 1, 0, validation.len()),
        )
    } else {
        let held = ((train.len() as f64 * args.val) as u64).max(1);
        if held >= train.len() {
            return Err("dataset needs at least one training and one validation record".into());
        }
        (
            select(train.len(), args.seed, held, limit(train.len() - held)),
            select(train.len(), args.seed, 0, held),
        )
    };
    println!(
        "{} positions ({} train, {} held out), {} threads",
        train.len() + separate.as_ref().map_or(0, Dataset::len),
        train_part.count,
        val_part.count,
        rayon::current_num_threads()
    );

    let steps_per_epoch = (train_part.count / args.batch).max(1);
    let steps = args.epochs * steps_per_epoch;
    if steps > u64::from(u32::MAX) {
        return Err("too many training steps".to_owned());
    }
    // Everything a resumed run must share with the run it continues.
    let settings = json!({
        "train": train.digests,
        "validation": separate.as_ref().map(|data| &data.digests),
        "train_count": train_part.count,
        "validation_count": val_part.count,
        "seed": args.seed, "batch": args.batch, "epochs": args.epochs,
        "lr": args.lr, "lam": args.lam, "scale": args.scale, "fv_scale": args.fv_scale,
        "half": H, "fact": args.fact, "mirror": args.mirror,
    });
    let loss = Loss {
        lambda: args.lam as f32,
        scale: args.scale as f32,
    };
    let evaluate = |net: &Net<H>| -> Result<f64, String> {
        let mut total = 0.0;
        for start in (0..val_part.count).step_by(args.batch as usize) {
            let end = (start + args.batch).min(val_part.count);
            let mut indices: Vec<u64> = (start..end)
                .map(|rank| val_part.order.get(val_part.start + rank))
                .collect();
            indices.sort_unstable();
            total += net.evaluate(&validation.read(&indices, &[])?, loss);
        }
        Ok(total / val_part.count as f64)
    };

    let mut net = Net::<H>::random(args.fv_scale, args.fact, args.seed);
    let mut done = 0;
    if let Some(path) = args.ckpt.as_ref().filter(|path| path.exists()) {
        let run = files::read_run(path)?;
        if run["settings"] != settings {
            return Err(format!(
                "{}: the checkpoint's data or settings differ from this run",
                path.display()
            ));
        }
        done = run["steps"].as_u64().ok_or("checkpoint without steps")?;
        files::load_state(&mut net, path, true)?;
        println!(
            "resumed at epoch {} step {}",
            done / steps_per_epoch + 1,
            done % steps_per_epoch
        );
    } else {
        if let Some(path) = &args.init {
            files::load_state(&mut net, path, false)?;
        }
        if let Some(path) = &args.init_bin {
            files::load_bin(&mut net, path)?;
        }
        println!("epoch 0 val_loss {:.6}", evaluate(&net)?);
    }

    let clock = Instant::now();
    let checkpoint = |net: &Net<H>, steps: u64| -> Result<(), String> {
        let run: Value = json!({"settings": settings, "steps": steps});
        args.ckpt
            .as_ref()
            .map_or(Ok(()), |path| files::save_state(net, Some(&run), path))
    };
    for epoch in done / steps_per_epoch + 1..=args.epochs {
        let order = AffinePermutation::new(train_part.count, args.seed * 1000 + epoch);
        let (mut total, mut seen) = (0.0, 0);
        let before = (epoch - 1) * steps_per_epoch;
        for step in done - before..steps_per_epoch {
            let start = step * args.batch;
            let mut indices: Vec<u64> = (start..(start + args.batch).min(train_part.count))
                .map(|rank| train_part.order.get(train_part.start + order.get(rank)))
                .collect();
            indices.par_sort_unstable();
            let mirror: Vec<bool> = if args.mirror {
                let mut rng = Rng::new(&[args.seed, epoch, step]);
                indices.iter().map(|_| rng.random() < 0.5).collect()
            } else {
                Vec::new()
            };
            let samples = train.read(&indices, &mirror)?;
            let rate = learning_rate(args.lr, done, steps);
            done += 1;
            total += net.train(&samples, loss, rate, done as u32);
            seen += samples.len();
            if (step + 1) % args.log_every == 0 {
                println!(
                    "  epoch {epoch} step {}/{steps_per_epoch} loss {:.6} {:.0}s",
                    step + 1,
                    total / seen as f64,
                    clock.elapsed().as_secs_f64()
                );
            }
            if (step + 1) % args.ckpt_every == 0 {
                checkpoint(&net, done)?;
            }
        }
        println!(
            "epoch {epoch} train_loss {:.6} val_loss {:.6} lr {:.2e} {:.0}s",
            total / seen.max(1) as f64,
            evaluate(&net)?,
            learning_rate(args.lr, done, steps),
            clock.elapsed().as_secs_f64()
        );
        checkpoint(&net, done)?;
        if let Some(path) = &args.save {
            files::save_state(&net, None, path)?;
        }
    }
    let note = format!(
        "{} positions, lam {:?}{}{}",
        train_part.count,
        args.lam,
        if args.fact { ", fact" } else { "" },
        if args.mirror { ", mirror" } else { "" }
    );
    files::export(&net, &args.out, &note)?;
    println!("wrote {}", args.out.display());
    Ok(())
}

fn main() {
    if std::env::args().any(|argument| argument == "--help" || argument == "-h") {
        println!("{USAGE}");
        return;
    }
    let result = parse(std::env::args().skip(1)).and_then(|args| {
        check_paths(&args)?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.threads)
            .build_global()
            .map_err(|e| e.to_string())?;
        if args.half == 512 {
            run::<512>(&args)
        } else {
            run::<256>(&args)
        }
    });
    if let Err(error) = result {
        eprintln!("train-halfkp: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(text: &str) -> Result<Args, String> {
        parse(text.split_whitespace().map(str::to_owned))
    }

    #[test]
    fn parses_the_recipe_and_refuses_bad_values() {
        let args =
            arguments("--data a b --val-data c --out n --fact --lr 5e-4 --half 512").unwrap();
        assert_eq!((args.data.len(), args.val_data.len()), (2, 1));
        assert!(args.fact && !args.mirror && args.half == 512);
        for bad in [
            "--out n",
            "--data a",
            "--data a --out n --batch 0",
            "--data a --out n --batch x",
            "--data a --out n --half 128",
            "--data a --out n --lam 2",
            "--data a --out n --val 1",
            "--data a --out n --lr 0",
            "--data a --out n --fv-scale 129",
            "--data a --out n --init-bin b",
            "--data a --out n --init-bin b --fv-scale 24 --init c",
            "--data a --out n --device mps",
        ] {
            assert!(arguments(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn learning_rate_decays_to_a_twentieth() {
        assert!((learning_rate(1.0, 0, 10) - 1.0).abs() < 1e-12);
        assert!((learning_rate(1.0, 5, 10) - 0.525).abs() < 1e-12);
        assert!((learning_rate(1.0, 10, 10) - 0.05).abs() < 1e-12);
    }

    #[test]
    fn a_resumed_run_ends_like_an_uninterrupted_one() {
        let dir = tempfile::tempdir().unwrap();
        let at = |name: &str| dir.path().join(name);
        // Records with king squares and scores that vary and no pieces but two.
        let data: Vec<u8> = (0..330usize)
            .flat_map(|i| {
                let mut record = vec![0, 1, (i % 251) as u8, 0, (i % 81) as u8, (i % 79) as u8];
                for slot in 0..76 {
                    let piece = match slot % 38 {
                        0 => 90 + i % 1400,
                        1 => 90 + i * 7 % 1400,
                        _ => 1548,
                    };
                    record.extend((piece as u16).to_le_bytes());
                }
                record
            })
            .collect();
        std::fs::write(at("data"), data).unwrap();
        let mut args =
            arguments("--data d --out n --batch 100 --epochs 2 --fact --mirror").unwrap();
        args.data = vec![at("data")];
        args.out = at("whole.bin");
        run::<256>(&args).unwrap();

        // Writing checkpoints changes nothing, and neither does going on from one.
        args.ckpt = Some(at("ckpt"));
        args.ckpt_every = 2;
        args.out = at("first.bin");
        run::<256>(&args).unwrap();
        let state = files::read_run(&at("ckpt")).unwrap();
        assert_eq!(state["steps"], 6);
        let mut net = Net::<256>::random(24, true, 1);
        let samples = Dataset::open(&args.data, false, None)
            .unwrap()
            .read(&(0..100).collect::<Vec<_>>(), &[])
            .unwrap();
        let loss = Loss {
            lambda: 1.0,
            scale: 600.0,
        };
        net.train(&samples, loss, 1e-3, 1);
        let reference = {
            files::save_state(&net, Some(&state), &at("middle")).unwrap();
            net.train(&samples, loss, 1e-3, 2);
            net.hidden1.value.clone()
        };
        files::load_state(&mut net, &at("middle"), true).unwrap();
        net.train(&samples, loss, 1e-3, 2);
        assert!(net.hidden1.value == reference);
        args.out = at("again.bin");
        run::<256>(&args).unwrap();
        let bytes = |name: &str| std::fs::read(at(name)).unwrap();
        assert!(bytes("whole.bin") == bytes("first.bin"));
        assert!(bytes("whole.bin") == bytes("again.bin"));

        args.lr = 1e-3;
        assert!(run::<256>(&args).unwrap_err().contains("settings differ"));
        args.out = at("data");
        assert!(check_paths(&args).unwrap_err().contains("is also"));
        args.out = at("new");
        assert!(check_paths(&args).is_ok());
        args.save = Some(at("./new"));
        assert!(check_paths(&args).is_err());
    }
}
