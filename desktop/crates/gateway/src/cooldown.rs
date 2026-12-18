//! A 429 affects subsequent completions on this provider only. Never sleep
//! on an utterance or forward arbitrary upstream headers or error details.
use axum::{
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const MAX_SECONDS: u64 = 60;

fn retry_seconds(headers: &HeaderMap) -> u64 {
    let mut values = headers.get_all(header::RETRY_AFTER).iter();
    let Some(value) = values.next().and_then(|v| v.to_str().ok()) else {
        return 1;
    };
    // Accept a single delta-seconds field. Absolute dates depend on clock
    // sync. Missing, invalid or ambiguous input gets a short local backoff.
    if values.next().is_some()
        || !(1..=20).contains(&value.len())
        || !value.bytes().all(|b| b.is_ascii_digit())
    {
        return 1;
    }
    value
        .parse::<u64>()
        .unwrap_or(MAX_SECONDS)
        .clamp(1, MAX_SECONDS)
}

fn reject(seconds: u64) -> Response {
    (
        StatusCode::TOO_MANY_REQUESTS,
        [
            (header::RETRY_AFTER, HeaderValue::from(seconds)),
            (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
        ],
    )
        .into_response()
}

fn seconds_left(now: Instant, until: Instant) -> u64 {
    let left = until.saturating_duration_since(now);
    (left.as_secs() + u64::from(left.subsec_nanos() != 0)).min(MAX_SECONDS)
}

#[derive(Clone, Default)]
pub(super) struct Cooldown(Arc<Mutex<Option<Instant>>>);

impl Cooldown {
    pub(super) fn rejection(&self) -> Option<Response> {
        self.remaining(Instant::now()).map(reject)
    }

    pub(super) fn limited(&self, headers: &HeaderMap) -> Response {
        let seconds = retry_seconds(headers);
        reject(self.extend(Instant::now(), seconds))
    }

    fn remaining(&self, now: Instant) -> Option<u64> {
        let until = (*self.0.lock().unwrap())?;
        (until > now).then(|| seconds_left(now, until))
    }

    fn extend(&self, now: Instant, seconds: u64) -> u64 {
        // Concurrent speculative responses can arrive out of order. A late
        // short interval cannot shorten an already active one.
        let next = now + Duration::from_secs(seconds);
        let mut deadline = self.0.lock().unwrap();
        let until = deadline.map_or(next, |prior| next.max(prior));
        *deadline = Some(until);
        seconds_left(now, until)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numeric_seconds_are_bounded_and_ambiguous_headers_back_off() {
        let mut headers = HeaderMap::new();
        assert_eq!(retry_seconds(&headers), 1);
        for (value, expected) in [
            ("0", 1),
            ("0007", 7),
            ("600", 60),
            ("99999999999999999999", 60),
            ("", 1),
            ("-4", 1),
            ("+3", 1),
            ("2.5", 1),
            ("3, 5", 1),
            ("Wed, 21 Oct 2015 07:28:00 GMT", 1),
            ("private upstream diagnostic", 1),
        ] {
            headers.insert(header::RETRY_AFTER, HeaderValue::from_static(value));
            assert_eq!(retry_seconds(&headers), expected);
        }
        headers.insert(header::RETRY_AFTER, HeaderValue::from_static("30"));
        headers.append(header::RETRY_AFTER, HeaderValue::from_static("15"));
        assert_eq!(retry_seconds(&headers), 1);
    }

    #[test]
    fn clones_share_a_monotonic_deadline_and_rejections_do_not_extend_it() {
        let state = Cooldown::default();
        let clone = state.clone();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert_eq!(state.remaining(start), None);
        assert_eq!(state.extend(start, 8), 8);
        assert_eq!(clone.remaining(at(999)), Some(8));
        assert_eq!(clone.extend(at(1000), 1), 7);
        assert_eq!(state.remaining(at(7999)), Some(1));
        assert_eq!(state.remaining(at(8000)), None);
        assert_eq!(clone.extend(at(9000), 1), 1);
        assert_eq!(state.extend(at(9000), 3), 3);
        assert_eq!(clone.remaining(at(12000)), None);
    }
}
