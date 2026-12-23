#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpinRange {
    pub(crate) min: u64,
    pub(crate) max: u64,
}

impl SpinRange {
    pub(crate) const fn new(min: u64, max: u64) -> Self {
        Self { min, max }
    }
}

pub(crate) fn print_spin_option(option_name: &str, default: u64, range: SpinRange) {
    println!(
        "option name {option_name} type spin default {default} min {} max {}",
        range.min, range.max
    );
}

/// Parse a USI spin option and enforce the same inclusive range advertised by
/// the `usi` response.  Keeping this check at the protocol boundary prevents a
/// malformed GUI command from turning into an unbounded allocation or worker
/// count deeper in the engine.
pub(crate) fn parse_spin_option(
    parts: &[&str],
    option_name: &str,
    range: SpinRange,
) -> Result<u64, String> {
    let raw = parts.get(3).copied().unwrap_or("<missing>");
    if parts.get(2) != Some(&"value") {
        return Err(format!(
            "info string invalid {option_name} value {raw}; expected setoption name {option_name} value <{}..={}>",
            range.min, range.max
        ));
    }
    let value = raw.parse::<u64>().map_err(|_| {
        format!(
            "info string invalid {option_name} value {raw}; expected {}..={}",
            range.min, range.max
        )
    })?;
    if value < range.min || value > range.max {
        return Err(format!(
            "info string invalid {option_name} value {value}; expected {}..={}",
            range.min, range.max
        ));
    }
    Ok(value)
}

pub(crate) fn parse_spin_option_or_report(
    parts: &[&str],
    option_name: &str,
    range: SpinRange,
) -> Option<u64> {
    match parse_spin_option(parts, option_name, range) {
        Ok(value) => Some(value),
        Err(error) => {
            println!("{error}");
            None
        }
    }
}

pub(crate) fn parse_check_option(parts: &[&str], option_name: &str) -> Result<bool, String> {
    let raw = parts.get(3).copied().unwrap_or("<missing>");
    if parts.get(2) != Some(&"value") {
        return Err(format!(
            "info string invalid {option_name} value {raw}; expected setoption name {option_name} value <true|false>"
        ));
    }
    match raw {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(format!(
            "info string invalid {option_name} value {raw}; expected true or false"
        )),
    }
}

pub(crate) fn parse_check_option_or_report(parts: &[&str], option_name: &str) -> Option<bool> {
    match parse_check_option(parts, option_name) {
        Ok(value) => Some(value),
        Err(error) => {
            println!("{error}");
            None
        }
    }
}

pub(crate) fn parse_unit_interval_option(parts: &[&str], option_name: &str) -> Result<f64, String> {
    let raw = parts.get(3).copied().unwrap_or("<missing>");
    if parts.get(2) != Some(&"value") {
        return Err(format!(
            "info string invalid {option_name} value {raw}; expected setoption name {option_name} value <0.0..=1.0>"
        ));
    }
    let value = raw.parse::<f64>().map_err(|_| {
        format!("info string invalid {option_name} value {raw}; expected 0.0..=1.0")
    })?;
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(format!(
            "info string invalid {option_name} value {raw}; expected 0.0..=1.0"
        ));
    }
    Ok(value)
}

pub(crate) fn parse_unit_interval_option_or_report(
    parts: &[&str],
    option_name: &str,
) -> Option<f64> {
    match parse_unit_interval_option(parts, option_name) {
        Ok(value) => Some(value),
        Err(error) => {
            println!("{error}");
            None
        }
    }
}
