//! Small, local multinomial naive Bayes intent model. Fit once from
//! delexicalized examples so all app slots share a single set of weights.
//! Its output space contains only final, reversible window operations and
//! desktop description. Strict slot checks still apply after classification.

use super::intent::{app, blocks_command};
use rt_protocol::{Action, Layout};
use std::{collections::HashMap, sync::OnceLock};

const TRAIN: &str = include_str!("../data/intent-train.tsv");
const LABELS: [&str; 7] = [
    "open", "focus", "left", "right", "max", "describe", "reject",
];
type Scores = [f32; LABELS.len()];
static MODEL: OnceLock<HashMap<&'static str, Scores>> = OnceLock::new();

fn train() -> HashMap<&'static str, Scores> {
    const ALPHA: f32 = 0.12;
    let mut weights = HashMap::new();
    let mut totals = [0.0; LABELS.len()];
    for line in TRAIN
        .lines()
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
    {
        let (label, example) = line.split_once('\t').expect("label and example");
        let index = LABELS
            .iter()
            .position(|&x| x == label)
            .expect("intent label");
        for word in example.split_whitespace() {
            weights.entry(word).or_insert([ALPHA; LABELS.len()])[index] += 1.;
            totals[index] += 1.;
        }
    }
    // Uniform class prior and additive smoothing. Per-token log likelihoods
    // turn scoring into a few additions with no floating point exponentials.
    let smoothing = ALPHA * weights.len() as f32;
    for row in weights.values_mut() {
        for (i, score) in row.iter_mut().enumerate() {
            *score = (*score / (totals[i] + smoothing)).ln();
        }
    }
    weights
}

pub(super) fn predict(text: &str) -> Option<Action> {
    if text.len() > 160 {
        return None;
    }
    let text = text
        .trim_end_matches(['.', '!', '?'])
        .to_ascii_lowercase()
        .replace('’', "'");
    let words: Vec<_> = text.split_whitespace().collect();
    let mut words = words.as_slice();
    if let ["can" | "could" | "would", "you", tail @ ..] = words {
        words = tail;
    }
    let words = words.strip_prefix(&["please"]).unwrap_or(words);
    let words = words.strip_suffix(&["please"]).unwrap_or(words);
    if words.len() > 11 || words.is_empty() || super::retracts_or_reports(words) {
        return None;
    }
    // Exclude questions about doing the action, negations, quotes and
    // arbitrary leading text even when their most likely label is positive.
    let first = words[0];
    if app(first).is_none()
        && !matches!(
            first,
            "start"
                | "get"
                | "bring"
                | "pull"
                | "fire"
                | "pop"
                | "load"
                | "let's"
                | "open"
                | "switch"
                | "go"
                | "make"
                | "focus"
                | "jump"
                | "take"
                | "return"
                | "activate"
                | "raise"
                | "tile"
                | "place"
                | "position"
                | "dock"
                | "push"
                | "set"
                | "align"
                | "send"
                | "shift"
                | "expand"
                | "fill"
                | "stretch"
                | "enlarge"
                | "maximise"
                | "put"
                | "what"
                | "which"
                | "list"
                | "show"
                | "what's"
                | "tell"
                | "give"
                | "left"
                | "right"
        )
    {
        return None;
    }
    let weights = MODEL.get_or_init(train);
    let mut scores = [0.0; LABELS.len()];
    let mut target = None;
    for &word in words {
        if blocks_command(word) {
            return None;
        }
        let feature = match word {
            "a" | "an" | "the" | "my" => continue,
            "about" | "should" => return None,
            _ => match app(word) {
                Some(value) => {
                    if target.replace(value).is_some() {
                        return None;
                    }
                    "@"
                }
                None if word == "@" => return None,
                _ => word,
            },
        };
        let row = weights.get(feature)?;
        for (score, &weight) in scores.iter_mut().zip(row) {
            *score += weight;
        }
    }
    let mut indices = [0, 1, 2, 3, 4, 5, 6];
    indices.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    // Abstain unless the top likelihood beats the runner-up by at least 4:1.
    if scores[indices[0]] - scores[indices[1]] < 4.0_f32.ln() {
        return None;
    }
    let winner = LABELS[indices[0]];
    if matches!(
        first,
        "what" | "which" | "list" | "show" | "what's" | "give" | "tell"
    ) {
        // Fragments such as "show me" and "what" have high likelihood in the
        // descriptive class but do not name anything on a desktop.
        let desktop = words.iter().any(|w| {
            matches!(
                *w,
                "desktop" | "screen" | "apps" | "app" | "windows" | "window" | "open"
            )
        });
        return (winner == "describe" && target.is_none() && desktop)
            .then_some(Action::DescribeDesktop);
    }
    let app = target?;
    let left = words.contains(&"left");
    let right = words.contains(&"right");
    let full = words.contains(&"full") || words.contains(&"screen");
    if left || right {
        let layout = match (winner, left, right, full) {
            ("left", true, false, false) => Layout::Left,
            ("right", false, true, false) => Layout::Right,
            _ => return None,
        };
        return Some(Action::SnapWindow { app, layout });
    }
    match winner {
        "open"
            if !full
                && matches!(
                    first,
                    "start" | "get" | "bring" | "pull" | "fire" | "pop" | "load" | "let's" | "open"
                ) =>
        {
            Some(Action::OpenApp { app })
        }
        "focus"
            if !full
                && matches!(
                    first,
                    "bring"
                        | "switch"
                        | "go"
                        | "make"
                        | "focus"
                        | "jump"
                        | "take"
                        | "return"
                        | "activate"
                        | "raise"
                        | "get"
                ) =>
        {
            Some(Action::FocusApp { app })
        }
        "max" if full || matches!(first, "expand" | "enlarge" | "maximise") => {
            Some(Action::SnapWindow {
                app,
                layout: Layout::Maximize,
            })
        }
        _ => None,
    }
}
