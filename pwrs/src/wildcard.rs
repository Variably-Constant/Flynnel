//! Name filters that take PowerShell's wildcards.
//!
//! A pattern is matched by the engine's own `WildcardPattern`, so it
//! means here what it means to `-like`: case-insensitive, with `*`, `?`,
//! `[a-z]` ranges and backtick escapes. Whether a text is a pattern at
//! all is the engine's answer too, from
//! `WildcardPattern.ContainsWildcardCharacters`, so a filter given plain
//! text keeps the meaning its cmdlet gave it before it took patterns.

use pwrs::prelude::*;

const WILDCARD_PATTERN: &str = "System.Management.Automation.WildcardPattern";

/// Whether `text` holds a wildcard character the engine would expand.
pub(crate) fn has_wildcards(text: &str) -> PsResult<bool> {
    let answer = PsType::from_name(WILDCARD_PATTERN)
        .call_static("ContainsWildcardCharacters", &[text.into_ps()?])?;
    bool::from_ps(&answer)
}

/// A case-insensitive pattern, made once and matched against many names.
pub(crate) struct Pattern {
    text: String,
    pattern: PsObject,
}

impl Pattern {
    pub(crate) fn new(text: &str) -> PsResult<Self> {
        let pattern = PsType::from_name(WILDCARD_PATTERN)
            .new(&[text.into_ps()?, "IgnoreCase".into_ps()?])?;
        Ok(Pattern { text: text.to_owned(), pattern })
    }

    /// Whether the whole of `name` matches. A malformed pattern, such as
    /// one with an unclosed `[`, is refused here as `-like` refuses it.
    pub(crate) fn matches(&self, name: &str) -> PsResult<bool> {
        let answer = self.pattern.call("IsMatch", &[name.into_ps()?]).map_err(|e| {
            crate::host::arg_err(format!(
                "-Name '{}' is not a wildcard pattern: {e}",
                self.text
            ))
            .terminating()
        })?;
        bool::from_ps(&answer)
    }
}

/// Refuses, while binding, a pattern `-like` would refuse, such as one
/// with an unclosed `[`; a name with no wildcard in it is taken as it is.
/// The engine parses a pattern at its first match, so one match is tried.
pub(crate) fn a_wildcard_pattern(value: &PsObject) -> PsResult<()> {
    let text = String::from_ps(value)?;
    if !has_wildcards(&text)? {
        return Ok(());
    }
    Pattern::new(&text)?
        .pattern
        .call("IsMatch", &["".into_ps()?])
        .map_err(|e| {
            PsError::new(
                ErrorCategory::InvalidArgument,
                "FlynnelArgument",
                format!("'{text}' is not a wildcard pattern: {e}"),
            )
        })?;
    Ok(())
}
