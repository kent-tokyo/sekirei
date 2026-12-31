//! The synthetic records, damaged input, and the command that reads them.

use sekirei_next_eval::input::{InputError, parse};
use sekirei_next_eval::outcome::Outcome;
use sekirei_next_eval::summary::{Counts, Table, report};

#[allow(dead_code)]
#[path = "../examples/analyze_rfp.rs"]
mod analyze_rfp;

const FIXTURE: &str = include_str!("fixtures/rfp.jsonl");

fn line(n: usize) -> &'static str {
    FIXTURE.lines().nth(n).unwrap()
}

fn reason(text: &str) -> InputError {
    parse(text).unwrap_err()
}

#[test]
fn the_specified_example_gives_two_two_three() {
    let table = Table::new(&parse(FIXTURE).unwrap(), 2);
    assert_eq!(
        table.total,
        Counts {
            overturned: 2,
            held: 2,
            unknown: 3,
            terminal: 3
        }
    );
    assert_eq!(table.total.overturn_rate(), Some(0.5));
    assert_eq!(table.total.unknown_rate(), Some(3.0 / 7.0));
    assert_eq!(table.root_mean_rate(), Some(0.5));
    // Depth 5 has no decided sample, so only depth 3 carries weight.
    assert_eq!(table.event_weighted_rate(), Some(0.5));
    assert_eq!(table.events_by_depth[&3], 30);
    assert_eq!(table.events_by_depth[&5], 30);
    assert_eq!(table.shortfalls, [-1, -1]);
    assert_eq!(table.by_slack[&0].decided(), 2);
    assert_eq!(table.by_slack[&3].decided(), 2);
    assert_eq!(table.by_raw[&Some(false)].decided(), 2);
    assert_eq!(table.by_raw[&Some(true)].decided(), 2);
    assert_eq!(table.mates, [1, 0]);
    assert_eq!(table.by_improving[&Some(true)].overturned, 1);
}

#[test]
fn no_samples_is_not_zero_percent() {
    let empty = Table::new(&parse("\n").unwrap(), 2);
    assert_eq!(empty.total.overturn_rate(), None);
    assert_eq!(empty.event_weighted_rate(), None);
    let text = report(&[]);
    assert!(text.contains("| all | 0 | 0 | 0 | n/a (few) | 0 | 0 |"));
    assert!(!text.contains("0.0%"));
}

#[test]
fn searches_to_the_same_depth_stay_out_of_the_main_table() {
    let control = line(0).replace("\"target_depth\":5", "\"target_depth\":3");
    let deeper = line(0).replace("\"target_depth\":5", "\"target_depth\":9");
    let records = parse(&format!("{FIXTURE}{control}\n{deeper}\n")).unwrap();
    assert_eq!(Table::new(&records, 2).total.decided(), 4);
    assert_eq!(Table::new(&records, 0).total.overturned, 1);
    let text = report(&records);
    assert_eq!(text.matches("## Searched").count(), 3);
    assert!(text.contains("## Searched 6 plies deeper"));
}

#[test]
fn missing_values_are_kept_as_missing() {
    let bare = r#"{"schema_version":1,"run_id":"a","sample_id":"b","root_id":"c","depth":1,
        "beta":-2147483648,"target_depth":3,"completed":true,"bound":"exact",
        "score":2147483647,"end_reason":"completed"}"#
        .replace('\n', "");
    let records = parse(&bare).unwrap();
    assert_eq!(records[0].slack(), None);
    assert_eq!(records[0].score_over_beta(), Some(u32::MAX.into()));
    assert_eq!(records[0].outcome(), Outcome::Held);
    let table = Table::new(&records, 2);
    assert!(table.events_by_depth.is_empty());
    let text = report(&records);
    assert!(text.contains("| slack n/a | 0 | 1 |"));
    assert!(text.contains("| improving n/a | 0 | 1 |"));
    assert!(text.contains("| raw eval n/a | 0 | 1 |"));
}

#[test]
fn slack_buckets_split_at_their_edges() {
    let text: String = [49, 50, 99, 100, 199, 200, 399, 400]
        .iter()
        .enumerate()
        .map(|(i, slack)| {
            line(1)
                .replace("s02", &format!("e{i}"))
                .replace("\"eval\":700", &format!("\"eval\":{}", 379 + slack))
                + "\n"
        })
        .collect();
    let table = Table::new(&parse(&text).unwrap(), 2);
    let held: Vec<u64> = table.by_slack.values().map(|c| c.held).collect();
    assert_eq!(held, [1, 2, 2, 2, 1]);
}

#[test]
fn damaged_input_is_reported_with_its_line() {
    let first = line(0);
    let second = |bad: String| format!("{first}\n\n{bad}\n");
    for (text, expected) in [
        (
            second(line(1).replace("\"schema_version\":1", "\"schema_version\":2")),
            "unknown schema_version 2",
        ),
        (second(first.to_string()), "duplicate search of sample s01"),
        (second(line(1)[..40].to_string()), "EOF"),
        (
            second(line(1).replace("\"score\":100", "\"score\":null")),
            "needs bound and score",
        ),
        (
            second(line(1).replace("\"exact\"", "\"unknown\"")),
            "needs bound and score",
        ),
        (
            second(line(1).replace("\"completed\":true", "\"completed\":false")),
            "contradicts end_reason",
        ),
        (
            second(line(1).replace("\"improving\"", "\"imrpoving\"")),
            "unknown field",
        ),
        (
            second(line(1).replace("\"beta\":100,", "")),
            "missing field",
        ),
        (
            second(line(1).replace("\"target_depth\":5", "\"target_depth\":2")),
            "target_depth at least depth",
        ),
        (
            second(line(1).replace("\"eval\":700", "\"eval\":378")),
            "RFP did not cut",
        ),
        (
            second(
                first
                    .replace("\"target_depth\":5", "\"target_depth\":3")
                    .replace("\"beta\":100", "\"beta\":101"),
            ),
            "differs from its earlier record",
        ),
    ] {
        let error = reason(&text);
        assert_eq!(error.line, 3, "{error}");
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn unfinished_searches_are_unknown_whatever_their_reason() {
    for end in ["node_limit", "aborted", "history_mismatch"] {
        let text = line(6).replace("node_limit", end);
        assert_eq!(parse(&text).unwrap()[0].outcome(), Outcome::Unknown);
    }
}

#[test]
fn a_negative_margin_still_needs_an_evaluation_at_beta() {
    let at = |eval: &str| {
        line(1)
            .replace("\"margin\":279", "\"margin\":-93")
            .replace("\"eval\":700", eval)
    };
    assert_eq!(parse(&at("\"eval\":100")).unwrap()[0].slack(), Some(0));
    assert!(parse(&at("\"eval\":99")).is_err());
}

#[test]
fn the_example_command_reads_the_fixture_and_rejects_bad_files() {
    let run = |path: Option<&str>| {
        let path = path.map(|p| format!("{}/{p}", env!("CARGO_MANIFEST_DIR")));
        analyze_rfp::run(path.as_deref())
    };
    let text = run(Some("tests/fixtures/rfp.jsonl")).unwrap();
    assert_eq!(text, report(&parse(FIXTURE).unwrap()));
    assert!(text.contains("| all | 2 | 2 | 4 | 50.0% (few) | 3 | 3 |"));
    assert!(run(Some("Cargo.toml")).unwrap_err().contains("line 1:"));
    assert!(run(Some("missing.jsonl")).is_err());
    assert!(run(None).unwrap_err().starts_with("usage:"));
}
