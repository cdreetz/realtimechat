//! Shared provider settings for the desktop and standalone inference gateway.
use reqwest::header::HeaderValue;

/// Validate the exact configured endpoint before enabling team routing.
/// An explicitly configured worker never inherits the foreground account.
pub fn prime_header(
    raw_base: Option<&str>,
    key: Option<&str>,
    team: Option<&str>,
) -> Result<Option<HeaderValue>, String> {
    let Some(team) = team else { return Ok(None) };
    // Match the configured string before URL normalization. A lookalike
    // origin, explicit port or path rewritten by the parser is not eligible.
    if !matches!(
        raw_base,
        Some("https://api.pinference.ai/api/v1" | "https://api.pinference.ai/api/v1/")
    ) || !key.is_some_and(|k| !k.is_empty() && k.bytes().all(|b| b.is_ascii_graphic()))
    {
        return Err(
            "RT_PRIME_TEAM_ID requires the Prime Inference URL and RT_CHAT_API_KEY.".into(),
        );
    }
    if !(1..=128).contains(&team.len())
        || !team
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err("Invalid RT_PRIME_TEAM_ID.".into());
    }
    let mut value = HeaderValue::from_str(team).map_err(|_| "Invalid RT_PRIME_TEAM_ID.")?;
    value.set_sensitive(true);
    Ok(Some(value))
}
