//! The little of USI that a fixed-node study needs.

use std::io::{self, BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::record::Score;

/// What one `go nodes` answered.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Answer {
    /// The `bestmove` token.
    pub mv: String,
    /// Last score reported.
    pub score: Score,
    /// Last depth reported.
    pub depth: u32,
}

/// Depth and score of an `info` line that carries both.
fn parse_info(line: &str) -> Option<(u32, Score)> {
    let tokens: Vec<&str> = line.split_whitespace().collect();
    if tokens.first() != Some(&"info") || tokens.get(1) == Some(&"string") {
        return None;
    }
    let after = |name| tokens.iter().position(|t| *t == name).map(|i| i + 1);
    let depth = tokens.get(after("depth")?)?.parse().ok()?;
    let i = after("score")?;
    let value = tokens.get(i + 1)?;
    let score = match *tokens.get(i)? {
        "cp" => Score::Cp(value.parse().ok()?),
        "mate" => Score::Mate(!value.starts_with('-')),
        _ => return None,
    };
    Some((depth, score))
}

/// A running engine.
pub struct Engine {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Engine {
    /// Start `path` and set `options` (`NAME=VALUE`).
    pub fn launch(path: &str, options: &[String]) -> io::Result<Self> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let input = child.stdin.take().expect("piped");
        let output = BufReader::new(child.stdout.take().expect("piped"));
        let mut engine = Self {
            child,
            input,
            output,
        };
        engine.send("usi")?;
        engine.until("usiok", |_| {})?;
        for option in options {
            let (name, value) = option.split_once('=').ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "option is not NAME=VALUE")
            })?;
            engine.send(&format!("setoption name {name} value {value}"))?;
        }
        engine.ready()?;
        Ok(engine)
    }

    fn send(&mut self, line: &str) -> io::Result<()> {
        writeln!(self.input, "{line}")?;
        self.input.flush()
    }

    /// Pass every line to `seen` until one starts with `prefix`.
    fn until(&mut self, prefix: &str, mut seen: impl FnMut(&str)) -> io::Result<String> {
        loop {
            let mut line = String::new();
            if self.output.read_line(&mut line)? == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("engine closed before {prefix}"),
                ));
            }
            seen(line.trim_end());
            if line.starts_with(prefix) {
                return Ok(line.trim_end().to_string());
            }
        }
    }

    fn ready(&mut self) -> io::Result<()> {
        self.send("isready")?;
        self.until("readyok", |_| {}).map(drop)
    }

    /// Search `position` (a whole command) with an empty table and history.
    pub fn search(&mut self, position: &str, nodes: u64) -> io::Result<Answer> {
        self.send("usinewgame")?;
        self.ready()?;
        self.send(position)?;
        self.send(&format!("go nodes {nodes}"))?;
        let mut last = None;
        let line = self.until("bestmove", |l| last = parse_info(l).or(last))?;
        let mv = line.split_whitespace().nth(1);
        match (mv, last) {
            (Some(mv), Some((depth, score))) => Ok(Answer {
                mv: mv.to_string(),
                score,
                depth,
            }),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("no move or score for {position}: {line}"),
            )),
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_lines() {
        let line = "info depth 7 score cp -12 nodes 3 pv 7g7f";
        assert_eq!(parse_info(line), Some((7, Score::Cp(-12))));
        let mate = "info depth 9 score mate -8 nodes 3";
        assert_eq!(parse_info(mate), Some((9, Score::Mate(false))));
        assert_eq!(parse_info("info string depth 1 score cp 1"), None);
    }
}
