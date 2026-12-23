use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{self, BufRead, Write};

use serde::{Deserialize, Serialize};

use crate::{Action, BuildConfig, VERSION, position_key, rank};

/// Written by [`save`]: positions are keyed without the move number.
const SCHEMA_VERSION: u32 = 2;

/// What a book's header line says about how it was made.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Header {
    /// The current header.
    Versioned(Versioned),
    /// The older header holding only a fingerprint.
    Fingerprint(Fingerprint),
}

/// The current header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Versioned {
    /// Header format version.
    #[serde(rename = "prior_book_schema_version")]
    pub schema_version: u32,
    /// Version of the program that built the book.
    pub producer_version: String,
    /// The settings it used, as written.
    pub build_config: serde_json::Value,
    /// Hash of the settings.
    pub build_config_fingerprint: u64,
}

/// The fingerprint-only header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fingerprint {
    /// Hash of the settings.
    pub build_config_fingerprint: u64,
}

/// A loaded book.
#[derive(Debug, Default)]
pub struct Book {
    header: Option<Header>,
    positions: HashMap<String, Vec<Action>>,
    /// Whether positions are stored under [`position_key`].
    keyed: bool,
}

impl Book {
    /// The header line, if the file had one.
    pub fn header(&self) -> Option<&Header> {
        self.header.as_ref()
    }

    /// Number of positions.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether the book has no positions.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Candidate moves of a position, best first; empty if it is not known.
    pub fn actions(&self, state: &str) -> &[Action] {
        let state = if self.keyed {
            position_key(state)
        } else {
            state
        };
        self.positions.get(state).map_or(&[], Vec::as_slice)
    }
}

#[derive(Deserialize)]
struct Entry {
    state: String,
    /// Recent moves the entry is conditioned on; unused here, always empty in
    /// the books this crate writes.
    #[serde(default)]
    context: Vec<String>,
    actions: Vec<Action>,
}

/// [`Entry`] as written, borrowing what it serializes.
#[derive(Serialize)]
struct EntryRef<'a> {
    state: &'a str,
    actions: &'a [Action],
}

fn validate(state: &str, context: &[String], actions: &[Action]) -> Result<(), &'static str> {
    if state.is_empty() {
        return Err("state must not be empty");
    }
    if context.iter().any(String::is_empty) {
        return Err("context actions must not be empty");
    }
    let unit = |value: f64| (0.0..=1.0).contains(&value);
    let mut names = HashSet::with_capacity(actions.len());
    for action in actions {
        if action.action.is_empty() || !names.insert(action.action.as_str()) {
            return Err("actions must be non-empty and unique");
        }
        if !action.weighted_count.is_finite()
            || action.weighted_count < 0.0
            || action.success_rate.is_some_and(|rate| !unit(rate))
            || action.mean_score.is_some_and(|score| !score.is_finite())
            || !unit(action.prior)
            || !unit(action.confidence)
        {
            return Err("statistic out of range");
        }
    }
    Ok(())
}

fn invalid(line: usize, message: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("opening book line {line}: {message}"),
    )
}

/// Read a book.
pub fn load(mut reader: impl BufRead) -> io::Result<Book> {
    let mut book = Book::default();
    // Entries conditioned on earlier moves are only checked for duplicates.
    let mut conditioned = HashSet::new();
    let mut line = String::new();
    let mut number = 0;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        number += 1;
        let text = line.trim_end_matches(['\r', '\n']);
        if text.trim().is_empty() {
            continue;
        }
        if number == 1
            && let Ok(header) = serde_json::from_str::<Header>(text)
        {
            if let Header::Versioned(versioned) = &header {
                let found = versioned.schema_version;
                if !(1..=SCHEMA_VERSION).contains(&found) {
                    return Err(invalid(
                        number,
                        format!("unsupported prior-book schema version {found}"),
                    ));
                }
                book.keyed = found >= 2;
            }
            book.header = Some(header);
            continue;
        }
        let mut entry: Entry =
            serde_json::from_str(text).map_err(|error| invalid(number, error))?;
        validate(&entry.state, &entry.context, &entry.actions)
            .map_err(|error| invalid(number, error))?;
        if book.keyed {
            entry.state = match position_key(&entry.state) {
                key if key.len() == entry.state.len() => entry.state,
                key => key.to_string(),
            };
        }
        let fresh = if entry.context.is_empty() {
            entry.actions.sort_by(rank);
            book.positions.insert(entry.state, entry.actions).is_none()
        } else {
            conditioned.insert((entry.context, entry.state))
        };
        if !fresh {
            return Err(invalid(number, "duplicate position"));
        }
    }
    Ok(book)
}

/// Fixed FNV-1a, so a fingerprint does not change between Rust releases.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Write a book and return the fingerprint of its settings.
pub fn save(
    positions: &BTreeMap<String, Vec<Action>>,
    config: &BuildConfig,
    mut writer: impl Write,
) -> io::Result<u64> {
    let fingerprint = fnv1a(&serde_json::to_vec(config)?);
    let header = Versioned {
        schema_version: SCHEMA_VERSION,
        producer_version: VERSION.to_string(),
        build_config: serde_json::to_value(config)?,
        build_config_fingerprint: fingerprint,
    };
    serde_json::to_writer(&mut writer, &header)?;
    writer.write_all(b"\n")?;
    for (state, actions) in positions {
        // A version 2 book is looked up without the move number.
        let state = position_key(state);
        validate(state, &[], actions)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        let entry = EntryRef { state, actions };
        serde_json::to_writer(&mut writer, &entry)?;
        writer.write_all(b"\n")?;
    }
    // A buffered writer's drop would swallow a late failure.
    writer.flush()?;
    Ok(fingerprint)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENTRY: &str = r#"{"state":"s","actions":[{"action":"b","count":1,"weighted_count":1.0,"success_rate":null,"mean_score":null,"prior":0.25,"confidence":0.1},{"action":"a","count":3,"weighted_count":3.0,"success_rate":0.5,"mean_score":0.5,"prior":0.75,"confidence":0.2}]}"#;

    fn read(text: &str) -> io::Result<Book> {
        load(text.as_bytes())
    }

    #[test]
    fn saves_and_loads() {
        let config = BuildConfig {
            min_count: 1,
            max_actions_per_state: 6,
            smoothing_alpha: 5.0,
        };
        let positions =
            BTreeMap::from([("s".to_string(), read(ENTRY).unwrap().actions("s").to_vec())]);
        let mut bytes = Vec::new();
        let fingerprint = save(&positions, &config, &mut bytes).unwrap();
        let book = load(bytes.as_slice()).unwrap();
        assert_eq!(book.len(), 1);
        assert_eq!(book.actions("s"), positions["s"]);
        assert!(book.actions("t").is_empty());
        match book.header().unwrap() {
            Header::Versioned(header) => {
                assert_eq!(header.build_config_fingerprint, fingerprint);
                assert_eq!(header.producer_version, VERSION);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn loads_older_forms_sorted() {
        let headerless = read(ENTRY).unwrap();
        assert!(headerless.header().is_none() && !headerless.is_empty());
        assert_eq!(headerless.actions("s")[0].action, "a");

        let old = read(&format!("{{\"build_config_fingerprint\":7}}\n\n{ENTRY}\n")).unwrap();
        assert!(
            matches!(old.header(), Some(Header::Fingerprint(f)) if f.build_config_fingerprint == 7)
        );

        let conditioned = ENTRY.replacen('{', "{\"context\":[\"x\"],", 1);
        assert_eq!(read(&format!("{ENTRY}\n{conditioned}")).unwrap().len(), 1);
    }

    #[test]
    fn only_version_two_ignores_the_move_number() {
        let sfen_entry = ENTRY.replace("\"state\":\"s\"", "\"state\":\"9/9 b - 3\"");
        let header = |version| {
            format!(
                "{{\"prior_book_schema_version\":{version},\"producer_version\":\"x\",\"build_config\":{{}},\"build_config_fingerprint\":1}}\n"
            )
        };
        let old = read(&format!("{}{sfen_entry}", header(1))).unwrap();
        assert!(old.actions("9/9 b - 5").is_empty());
        assert_eq!(old.actions("9/9 b - 3").len(), 2);

        let new = read(&format!("{}{sfen_entry}", header(2))).unwrap();
        assert_eq!(new.actions("9/9 b - 5").len(), 2);

        let later = sfen_entry.replace("b - 3", "b - 9");
        assert!(read(&format!("{}{sfen_entry}\n{later}", header(2))).is_err());
        assert!(read(&format!("{}{sfen_entry}\n{later}", header(1))).is_ok());
    }

    #[test]
    fn rejects_bad_files() {
        let future = r#"{"prior_book_schema_version":3,"producer_version":"x","build_config":{},"build_config_fingerprint":1}"#;
        for bad in [
            future.to_string(),
            "x".to_string(),
            format!("{ENTRY}\n{ENTRY}"),
            ENTRY.replace("\"state\":\"s\"", "\"state\":\"\""),
            ENTRY.replace("\"prior\":0.25", "\"prior\":2.0"),
            ENTRY.replace("\"action\":\"b\"", "\"action\":\"a\""),
            ENTRY.replacen('{', "{\"context\":[\"\"],", 1),
        ] {
            assert!(read(&bad).is_err(), "{bad}");
        }
    }
}
