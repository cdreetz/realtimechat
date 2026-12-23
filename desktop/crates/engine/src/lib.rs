//! Clock-injected, nonblocking turn scheduler. Drive one engine per conversation.
//! The driver owns transport, host authorization, execution and audio playback.

pub use intent::{
    blocks_command, launch_placement, point_color, point_label_matches, stop_phrase, visual_request,
};
use rt_protocol::{Action, App, ChromeMode};
pub use veto::retracts_or_reports;

/// Transcript updates replace the entire current hypothesis. All IDs are
/// engine-generated and unique for the lifetime of this session.
#[derive(Debug, Clone)]
pub enum Input {
    SpeechStart,
    Transcript {
        text: String,
        is_final: bool,
    },
    /// A final question routed by the controller. The planner receives
    /// neither its text nor its response.
    LocalQuestion,
    /// A fully separated, final conversation prompt. The driver has adopted
    /// any valid early native operation. Its result cannot control this answer.
    IndependentQuestion {
        text: String,
    },
    LocalAnswer {
        id: u64,
        text: String,
        /// Optional concise rendition of a detailed local result.
        speech: Option<String>,
    },
    ModelText {
        id: u64,
        text: String,
    },
    ModelDone {
        id: u64,
        calls: Vec<Action>,
    },
    ModelError {
        id: u64,
        error: String,
    },
    ActionResult {
        id: u64,
        ok: bool,
        detail: String,
    },
    Interrupt,
    Tick,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    /// Resolve this turn outside of the chat model. Only a matching
    /// LocalAnswer can complete this request.
    LocalQuestion {
        id: u64,
    },
    /// Clear this turn's context, cancel outstanding host work and stop playback.
    Reset {
        turn: u64,
    },
    /// Start one inference request, including previous action results for this turn.
    Plan {
        id: u64,
        text: String,
        speculative: bool,
    },
    CancelPlan {
        id: u64,
    },
    /// A revised transcript withdrew this early action. Signal its host
    /// cancellation flag and ignore late completions without ending the turn.
    CancelAction {
        id: u64,
    },
    /// Show candidate actions without executing them.
    Preview {
        actions: Vec<Action>,
    },
    /// Dispatch once. The driver must require explicit authorization for typing.
    Execute {
        id: u64,
        action: Action,
        early: bool,
    },
    /// Append text immediately, independently of synthesis/playback.
    Reply {
        text: String,
    },
    /// Queue an ordered phrase without blocking dispatch.
    Speak {
        text: String,
    },
    Error {
        message: String,
    },
    /// Abort playback and outstanding work; discard late ASR from this turn.
    Interrupted,
    /// Generation ended. After Error, discard playback and the unfinished
    /// answer. Otherwise keep the completed answer and let its audio drain.
    Done,
}

mod classifier;
mod intent;
mod placement;
#[cfg(test)]
mod recorded;
mod speculation;
mod speech;
pub mod vad;
mod veto;

use intent::Intent;
use speech::Phrases;
use std::collections::VecDeque;

pub const MAX_INPUT_BYTES: usize = 16 * 1024;
const MAX_OUTPUT_BYTES: usize = 16 * 1024;
const MAX_ACTIONS: usize = 12;
const MAX_ROUNDS: usize = 5;
const MAX_SPECULATIONS: usize = 2;
const WINDOW_REFERENCE_MS: u64 = 30_000;

/// Opt-in pause threshold for the last speculative voice request.
pub const VOICE_QUIET_GATE_MS: usize = 100;

/// Bind a standalone launch clause using the same exact final grammar as
/// the foreground engine. This never extracts a command from a longer turn.
pub fn chrome_request(text: &str) -> Option<rt_protocol::ChromeMode> {
    if text.len() > MAX_INPUT_BYTES
        || !text.split_whitespace().any(|token| {
            token
                .trim_end_matches(['.', '?', '!', ','])
                .eq_ignore_ascii_case("chrome")
        })
    {
        return None;
    }
    let request = intent::parse(text.trim(), true, false, None);
    match request.actions.as_slice() {
        [Action::Chrome { mode }] if request.complete => Some(*mode),
        _ => None,
    }
}

/// Stable word key for one literal, unconditional Chrome launch clause.
/// The caller must separately validate a growing independent question
/// before considering early activation. This never splits a transcript,
/// grants consent, or changes standalone Chrome's final-only scheduling.
pub fn plain_chrome_open(clause: &str) -> Option<String> {
    if clause.len() > 160 {
        return None;
    }
    // Use the same comma or period boundary as the parallel question
    // splitter. A question mark or exclamation point is not such a join.
    let clause = clause.trim_matches(' ');
    let clause = clause
        .strip_suffix([',', '.'])
        .unwrap_or(clause)
        .trim_end_matches(' ');
    if !clause
        .bytes()
        .all(|b| b.is_ascii_alphabetic() || matches!(b, b' ' | b','))
        || chrome_request(clause) != Some(rt_protocol::ChromeMode::Open)
    {
        return None;
    }
    // Normalize punctuation only *after* strict parsing. Keep every word
    // so a revised verb or qualifier cannot count as agreement.
    let mut key = String::with_capacity(clause.len());
    for word in clause.split([' ', ',']).filter(|w| !w.is_empty()) {
        // Final-only Chrome accepts an explicit "even if already running"
        // reassurance. It is outside the narrower early launch grammar.
        if word.eq_ignore_ascii_case("if") {
            return None;
        }
        if !key.is_empty() {
            key.push(' ');
        }
        key.push_str(word);
    }
    key.make_ascii_lowercase();
    Some(key)
}

/// Session counters contain no transcripts, window data or tool arguments.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub turns: u64,
    pub revisions: u64,
    pub speculations: u64,
    pub reused: u64,
    pub stale_events: u64,
    pub deduplicated: u64,
    pub early_actions: u64,
    pub actions: u64,
    pub rounds: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Phase {
    #[default]
    Idle,
    Listening,
    Committed,
}

struct Plan {
    id: u64,
    expected_launch: Option<App>,
    held: String,
    // Some(empty) means the speculative response finished without tools.
    completed: Option<Vec<Action>>,
    bytes: usize,
}

/// A logical receipt, never a native handle. The driver must resolve this
/// exact ID or decline the dependent move, never select another window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowSource {
    Foreground(u64),
    Parallel(u64),
}

/// Session-local evidence from a host reply. A failed operation may
/// explain a clarification, but cannot authorize a later window move.
#[derive(Clone, Copy)]
struct WindowResult {
    target: intent::WindowRef,
    at: u64,
    source: Option<WindowSource>,
}

// A split request can finish speaking before its host receipt arrives.
// Neither half alone establishes a target for the next utterance.
#[derive(Clone, Copy)]
enum ParallelWindow {
    Pending {
        target: intent::WindowRef,
        wire: u64,
        placement_follows: bool,
    },
    Received(WindowResult),
}

/// Per-turn state is dropped on the next speech onset. No task awaits a
/// network request, speech synthesizer or host operation in this scheduler.
#[derive(Default)]
struct Turn {
    phase: Phase,
    voice: bool,
    text: String,
    intent: Intent,
    placement: Option<placement::Observation>,
    chrome_endpoint: placement::Endpoint,
    placement_observed: bool,
    placement_revised: bool,
    timing: speculation::Timing,
    speculations: usize,
    speculative_failure: bool,
    plan: Option<Plan>,
    local_question: Option<u64>,
    independent: bool,
    rounds: usize,
    pending: VecDeque<Action>,
    active: Option<u64>,
    active_placement: Option<WindowSource>,
    withdrawn: Option<Action>,
    attempted: Vec<Action>,
    // Launch only can verify activation, but never authorizes a window pin.
    confirmed_activation: Option<App>,
    last_result: Option<String>,
    previous_window: Option<WindowResult>,
    // Bounded by MAX_ACTIONS. A non-window response clears the latest
    // reference but not earlier same-turn receipts for a named correction.
    window_results: Vec<Option<WindowResult>>,
    failed: bool,
    phrases: Phrases,
    output_bytes: usize,
}

impl Turn {
    fn window_result(&self) -> Option<WindowResult> {
        self.window_results.last().copied().flatten()
    }

    fn placement_source(&self, target: intent::WindowRef) -> Option<WindowSource> {
        if self.intent.previous_app {
            return self.previous_window.filter(|r| r.target == target)?.source;
        }
        self.window_results
            .iter()
            .rev()
            .flatten()
            .find(|r| r.target == target)?
            .source
    }
}

pub struct Engine {
    online: bool,
    live: bool,
    limited: bool,
    mac_tools: bool,
    screen_review: bool,
    forecasts: bool,
    next_id: u64,
    stats: Stats,
    turn: Turn,
    private_input: bool,
    recent_window: Option<WindowResult>,
    parallel_window: Option<ParallelWindow>,
}

impl Engine {
    pub fn new(online: bool) -> Self {
        Self {
            online,
            live: false,
            limited: false,
            mac_tools: false,
            screen_review: false,
            forecasts: false,
            next_id: 0,
            stats: Stats::default(),
            turn: Turn::default(),
            private_input: false,
            recent_window: None,
            parallel_window: None,
        }
    }

    /// Inform spoken guidance only. Host authority remains with the driver.
    pub fn with_live_guidance(mut self, live: bool) -> Self {
        self.live = live;
        self
    }

    /// Describes the configured session. This cannot authorize an action.
    pub fn with_available_tools(mut self, mac: bool, screen: bool, forecasts: bool) -> Self {
        self.mac_tools = mac;
        self.screen_review = screen;
        self.forecasts = forecasts;
        self
    }

    /// Reflect the launcher restriction in both text and speech.
    pub fn with_launch_guidance(mut self, limited: bool) -> Self {
        self.limited = self.live && limited;
        self
    }

    /// Keep the UI and voice response tied to the current launcher's mode names.
    pub fn launch_restriction(&self) -> &'static str {
        if self.mac_tools {
            "Launch only. Open Check setup for Accessibility. Then choose Live control in Session settings and click Apply and restart."
        } else {
            "Launch only. Start a full live control session to use this command."
        }
    }

    /// Fixed wording for a denied movement receipt and its spoken reply.
    /// Never repeat a window label, file name or desktop observation here.
    pub fn movement_guidance(&self) -> Option<&'static str> {
        match (self.limited, self.live, self.mac_tools) {
            (true, _, _) => Some(self.launch_restriction()),
            (false, false, true) => Some("Preview only. No window moved. Open Check setup for Accessibility. Then choose Live control in Session settings and click Apply and restart."),
            _ => None,
        }
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Called at speech onset when a final, named launch is still waiting
    /// for focus. It can explain a clarification on this turn only. A later
    /// receipt cannot retroactively authorize a pronoun in this transcript.
    pub fn hint_unverified_launch(&mut self, app: App, started_ms: u64) {
        if self.live
            && !self.limited
            && self.turn.phase == Phase::Listening
            && self.turn.previous_window.is_none()
            && self.turn.text.is_empty()
            && self.turn.attempted.is_empty()
        {
            self.turn.previous_window = Some(WindowResult {
                target: intent::WindowRef::App(app),
                at: started_ms,
                source: None,
            });
        }
    }

    /// A locally recognized final with a control label, native window or dictation payload
    /// must stay out of planner history. Remains valid through Done until the
    /// next SpeechStart, even if an earlier failure prevented dispatch.
    pub fn private_input(&self) -> bool {
        self.private_input
    }

    /// Literal editor payloads always use the reviewed dictation path,
    /// even when they contain words that resemble other requests.
    pub fn is_dictation(&self, text: &str) -> bool {
        intent::dictation(text.trim(), self.turn.voice).is_some()
    }

    /// An attempted move can reach the OS even if its receipt was withdrawn.
    pub fn attempted_placement(&self) -> bool {
        self.turn
            .attempted
            .iter()
            .chain(self.turn.withdrawn.iter())
            .any(|a| matches!(a, Action::SnapWindow { .. }))
    }

    /// The prior receipt required by this active SnapWindow or Chrome
    /// Follow. A named standalone move never borrows a previous turn.
    pub fn placement_source(&self, id: u64) -> Option<WindowSource> {
        if self.turn.active == Some(id) {
            self.turn.active_placement
        } else {
            None
        }
    }

    /// Latest verified foreground result for adoption into a split turn.
    /// Never substitute a previous turn or an earlier, unrelated receipt.
    pub fn confirmed_window_source(&self, app: App) -> Option<WindowSource> {
        if self.turn.failed || self.turn.withdrawn.is_some() {
            return None;
        }
        self.turn
            .window_result()
            .filter(|r| r.target == intent::WindowRef::App(app))?
            .source
    }

    /// Count only verified, successful early steps in their original order.
    /// The in-flight operation, if any, must be adopted under its original ID.
    /// No continuation is allowed after a failure, withdrawal or revision.
    pub fn confirmed_prefix(&self, sequence: &[Action]) -> Option<usize> {
        let t = &self.turn;
        if t.phase != Phase::Listening
            || t.failed
            || t.withdrawn.is_some()
            || !sequence.starts_with(&t.attempted)
        {
            return None;
        }
        t.attempted
            .len()
            .checked_sub(usize::from(t.active.is_some()))
    }

    /// Bind only the verified prefix or host operation adopted for this
    /// final split. The next input must commit the independent question.
    pub fn bind_parallel_window(&mut self, steps: &[Action], wire: Option<u64>) {
        if self.turn.phase != Phase::Listening {
            return;
        }
        self.parallel_window = None;
        let target = match steps {
            [Action::OpenApp { app }] => intent::WindowRef::App(*app),
            [Action::OpenApp { app }, Action::SnapWindow { app: target, .. }] if app == target => {
                intent::WindowRef::App(*app)
            }
            // A split cannot infer a pronoun or disambiguate a pair.
            [Action::Chrome {
                mode:
                    ChromeMode::Open
                    | ChromeMode::NewWindow
                    | ChromeMode::OpenAt(_)
                    | ChromeMode::NewWindowAt(_)
                    | ChromeMode::Place(_),
            }] => intent::WindowRef::Chrome,
            _ => return,
        };
        let Some(done) = self.confirmed_prefix(steps) else {
            return;
        };
        if done == steps.len() {
            if wire.is_none() {
                self.parallel_window = self
                    .turn
                    .window_result()
                    .filter(|r| r.source.is_some() && r.target == target)
                    .map(ParallelWindow::Received);
            }
        } else if let Some(wire) = wire.filter(|&id| id != 0) {
            self.parallel_window = Some(ParallelWindow::Pending {
                target,
                wire,
                placement_follows: done == 0 && steps.len() == 2,
            });
        }
    }

    /// The driver allocates increasing wire IDs. A successful launch in a
    /// pair must hand off to a fresh placement before any reference is valid.
    pub fn parallel_result(&mut self, wire: u64, ok: bool, next_wire: Option<u64>, now_ms: u64) {
        let Some(ParallelWindow::Pending {
            target,
            wire: expected,
            placement_follows,
        }) = self.parallel_window
        else {
            return;
        };
        if wire != expected {
            return;
        }
        self.parallel_window = None;
        if self.turn.phase == Phase::Listening {
            return;
        }
        if ok && placement_follows {
            if let Some(next) = next_wire.filter(|&next| next > wire) {
                self.parallel_window = Some(ParallelWindow::Pending {
                    target,
                    wire: next,
                    placement_follows: false,
                });
            }
        } else if next_wire.is_none() {
            let result = WindowResult {
                target,
                at: now_ms,
                source: (ok && !self.limited).then_some(WindowSource::Parallel(wire)),
            };
            if self.turn.phase == Phase::Idle {
                self.recent_window = Some(result);
            } else {
                self.parallel_window = Some(ParallelWindow::Received(result));
            }
        }
    }

    /// Bind a model request to a single named launch. Only the host can
    /// report its outcome. A revision drops the bound plan with its ID.
    pub fn bind_launch(&mut self, id: u64, app: App) {
        if let Some(plan) = self.turn.plan.as_mut().filter(|p| p.id == id) {
            plan.expected_launch = Some(app);
        }
    }

    /// Enable acoustic confusion handling for this microphone utterance only.
    /// The default after every SpeechStart is verbatim input.
    pub fn mark_voice(&mut self) {
        if self.turn.phase == Phase::Listening {
            self.turn.voice = true;
        }
    }

    /// Opt-in replacement for Input::Tick only. While speech is active,
    /// reserve the second attempt until a short pause, regardless of how
    /// the recognizer punctuated the text. Recheck on each tick so resumed
    /// speech closes the gate. After VAD End the normal timer still applies.
    pub fn tick_with_quiet_gate(&mut self, now_ms: u64, vad: &vad::Vad) -> Vec<Effect> {
        if self.turn.voice
            && self.turn.speculations + 1 == MAX_SPECULATIONS
            && vad.speaking()
            && vad.quiet_ms() < VOICE_QUIET_GATE_MS
        {
            return Vec::new();
        }
        self.push(Input::Tick, now_ms)
    }

    /// Feed cumulative ASR snapshots, callbacks, or a periodic monotonic clock
    /// tick. Dispatch returned effects in order. The IDs fence off late results
    /// even if cancellation raced a provider or the desktop.
    pub fn push(&mut self, input: Input, now_ms: u64) -> Vec<Effect> {
        let mut out = Vec::new();
        // A routed replacement is never authority for another operation
        // while a Chrome follow-up is awaiting its exact speech final.
        if self.pending_chrome_endpoint()
            && matches!(
                input,
                Input::LocalQuestion | Input::IndependentQuestion { .. }
            )
        {
            self.resolve_chrome_endpoint("", true, &mut out);
            return out;
        }
        if self.parallel_window.is_some()
            && self.turn.phase == Phase::Listening
            && !matches!(input, Input::LocalQuestion)
            && !matches!(input, Input::IndependentQuestion { .. } if self.online)
        {
            self.parallel_window = None;
        }
        match input {
            Input::SpeechStart => {
                self.cancel_plan(&mut out);
                self.parallel_window = None;
                self.private_input = false;
                self.turn = Turn {
                    phase: Phase::Listening,
                    // A reference belongs to the immediately following
                    // turn only. Barge-in discards the unfinished turn.
                    previous_window: self.recent_window.take(),
                    ..Turn::default()
                };
                self.stats.turns += 1;
                out.push(Effect::Reset {
                    turn: self.stats.turns,
                });
            }
            Input::Interrupt => self.interrupt(&mut out),
            Input::Tick => {
                let t = &mut self.turn;
                if t.phase == Phase::Listening
                    && self.online
                    && t.plan.is_none()
                    && !t.failed
                    && t.active.is_none()
                    && t.pending.is_empty()
                    && !t.intent.complete
                    && !t.speculative_failure
                    && t.speculations < MAX_SPECULATIONS
                    && t.timing.due(now_ms, &t.text, t.intent.actions.is_empty())
                {
                    self.start_plan(true, &mut out);
                }
            }
            Input::Transcript { text, is_final } if self.turn.phase == Phase::Listening => {
                self.transcript(text, is_final, now_ms, &mut out);
            }
            Input::IndependentQuestion { text }
                if self.turn.phase == Phase::Listening && self.online =>
            {
                if text.trim().is_empty()
                    || text.len() > MAX_INPUT_BYTES
                    || stop_phrase(&text).is_some()
                {
                    self.interrupt(&mut out);
                    return out;
                }
                self.cancel_plan(&mut out);
                if let Some(id) = self.turn.active {
                    out.push(Effect::CancelAction { id });
                }
                if !self.turn.intent.actions.is_empty() {
                    out.push(Effect::Preview { actions: vec![] });
                }
                self.private_input = false;
                self.recent_window = None;
                self.turn = Turn {
                    phase: Phase::Committed,
                    independent: true,
                    text,
                    ..Turn::default()
                };
                self.start_plan(false, &mut out);
            }
            Input::LocalQuestion if self.turn.phase == Phase::Listening => {
                self.cancel_plan(&mut out);
                if let Some(id) = self.turn.active {
                    out.push(Effect::CancelAction { id });
                }
                if !self.turn.intent.actions.is_empty() {
                    out.push(Effect::Preview { actions: vec![] });
                }
                self.next_id += 1;
                self.private_input = true;
                self.recent_window = None;
                self.turn = Turn {
                    phase: Phase::Committed,
                    local_question: Some(self.next_id),
                    ..Turn::default()
                };
                out.push(Effect::LocalQuestion { id: self.next_id });
            }
            Input::LocalAnswer { id, text, speech } if self.turn.local_question == Some(id) => {
                let spoken = speech.as_deref().unwrap_or(&text);
                if !text.is_empty()
                    && text.len() <= MAX_OUTPUT_BYTES
                    && !spoken.is_empty()
                    && spoken.len() <= MAX_OUTPUT_BYTES
                {
                    self.turn.phrases.append(spoken);
                    out.push(Effect::Reply { text });
                    self.turn.phrases.ready(&mut out);
                    self.turn.phrases.flush(&mut out);
                } else {
                    self.parallel_window = None;
                    out.push(Effect::Error {
                        message: "Invalid local answer.".into(),
                    });
                }
                self.finish(&mut out);
            }
            Input::ActionResult { id, ok, detail } if self.turn.active == Some(id) => {
                self.turn.active = None;
                if ok && self.limited {
                    if let Some(Action::OpenApp { app }) = self.turn.attempted.last() {
                        self.turn.confirmed_activation = Some(*app);
                    }
                }
                let window =
                    self.turn
                        .attempted
                        .last()
                        .and_then(intent::window_ref)
                        .map(|target| WindowResult {
                            target,
                            at: now_ms,
                            source: (ok && !self.limited).then_some(WindowSource::Foreground(id)),
                        });
                self.turn.window_results.push(window);
                // A consented visual answer is the response itself, not a
                // short host receipt. Preserve it up to the reply byte limit.
                self.turn.last_result = Some(
                    if ok && matches!(self.turn.attempted.last(), Some(Action::Look { .. })) {
                        let mut detail = detail;
                        detail.truncate(detail.floor_char_boundary(MAX_OUTPUT_BYTES));
                        detail
                    } else {
                        detail.chars().take(512).collect()
                    },
                );
                // Never continue a dependent sequence after a denied or failed step.
                self.turn.failed = !ok;
                self.advance(&mut out);
            }
            Input::ModelText { id, text } if self.accepts(id) => {
                if self.turn.plan.as_ref().unwrap().expected_launch.is_some() {
                    // A provider's narration is never evidence that a launch succeeded.
                    return out;
                }
                if text.len() > MAX_OUTPUT_BYTES - self.turn.output_bytes {
                    self.model_error("Reply exceeded the output limit.".into(), &mut out);
                } else if !text.is_empty() {
                    self.turn.output_bytes += text.len();
                    let plan = self.turn.plan.as_mut().unwrap();
                    plan.bytes += text.len();
                    if self.turn.phase == Phase::Listening {
                        plan.held.push_str(&text);
                    } else {
                        self.reply(text, &mut out);
                    }
                }
            }
            Input::ModelDone { id, calls } if self.accepts(id) => {
                let expected = self.turn.plan.as_ref().unwrap().expected_launch;
                if (self.turn.independent && !calls.is_empty())
                    || expected.is_some_and(|app| calls != [Action::OpenApp { app }])
                    || calls.iter().any(Action::local_only)
                {
                    self.model_error("Rejected a tool call outside the requested scope.".into(), &mut out);
                } else if calls.len() > MAX_ACTIONS || calls.iter().any(|action|
                    matches!(action, Action::TypeText { text, .. } if text.len() > 4096)
                ) {
                    self.model_error("Model exceeded the action limit.".into(), &mut out);
                } else if self.turn.phase == Phase::Listening {
                    self.turn.plan.as_mut().unwrap().completed = Some(calls);
                } else {
                    self.complete_plan(calls, &mut out);
                }
            }
            Input::ModelError { id, error } if self.accepts(id) => {
                self.model_error(error, &mut out)
            }
            _ => self.stats.stale_events += 1,
        }
        out
    }

    fn accepts(&self, id: u64) -> bool {
        self.turn
            .plan
            .as_ref()
            .is_some_and(|p| p.id == id && p.completed.is_none())
    }

    fn transcript(&mut self, text: String, is_final: bool, now_ms: u64, out: &mut Vec<Effect>) {
        // Only a fresh controller observation may carry evidence across
        // hypotheses. Typed, synthetic and routed prefixes break continuity.
        self.turn.placement = None;
        if self.turn.placement_observed && self.turn.text != text {
            // A conflicting or shortened command may be a correction.
            // A stale identical update can clear the sample sequence, but
            // must not erase the fact that a direction was already heard.
            self.turn.placement_revised = true;
        }
        if text.len() > MAX_INPUT_BYTES {
            self.interrupt(out);
            out.push(Effect::Error {
                message: "Transcript exceeded the turn limit.".into(),
            });
            return;
        }
        let text = text.trim();
        if stop_phrase(text).is_some() || (is_final && text.is_empty()) {
            self.interrupt(out);
            return;
        }
        if self.pending_chrome_endpoint() {
            self.resolve_chrome_endpoint(text, is_final, out);
            return;
        }
        // An eligible private decode restores its observation after push.
        // Ordinary and routed snapshots cannot sustain that sequence.
        self.invalidate_chrome_endpoint();
        let changed = self.turn.text != text;
        if !changed && !is_final {
            if self.turn.voice {
                self.turn.timing.repeat(now_ms);
            }
            return;
        }
        if changed {
            if !text.starts_with(&self.turn.text) {
                self.stats.revisions += 1;
            }
            self.cancel_plan(out);
            self.turn.speculative_failure = false;
            if self.online && !is_final && self.turn.speculations < MAX_SPECULATIONS {
                self.turn.timing.observe(
                    text,
                    now_ms,
                    self.turn.speculations + 1 == MAX_SPECULATIONS,
                    self.turn.voice,
                );
            }
            self.turn.text.clear();
            self.turn.text.push_str(text);
        }
        self.turn.previous_window = self.turn.previous_window.filter(|window| {
            now_ms
                .checked_sub(window.at)
                .is_some_and(|age| age <= WINDOW_REFERENCE_MS)
        });
        let recent = self
            .turn
            .previous_window
            .filter(|w| w.source.is_some())
            .map(|w| w.target);
        let next = intent::parse(text, is_final, self.turn.voice, recent);
        if is_final {
            // A shortened final may omit a move already attempted. A local
            // summary can still include the earlier receipt.
            self.private_input = (self.live && self.attempted_placement())
                || matches!(
                    next.question,
                    Some(
                        intent::Question::WindowControls
                            | intent::Question::WhichApp(_)
                            | intent::Question::Placement
                            | intent::Question::Chrome
                            | intent::Question::DesktopFile
                            | intent::Question::Screen
                            | intent::Question::Point
                            | intent::Question::Workspaces
                            | intent::Question::Minimize
                    )
                )
                || next.actions.iter().any(|action| {
                    action.local_only()
                    // A direct placement can mention a previous window
                    // and its local verification status. Neither belongs
                    // in the next unrelated model conversation.
                    || (self.live && matches!(action, Action::SnapWindow { .. }))
                    || matches!(
                        action,
                        Action::PressNamedControl { .. } | Action::TypeText { .. }
                    )
                });
        }
        // Only early actions can be active while listening. A revision can
        // invalidate one even when the replacement is still incomplete.
        if let Some(id) = self.turn.active {
            let valid = if is_final && !next.complete {
                &next.actions[..next.settled]
            } else {
                &next.actions
            };
            if !self
                .turn
                .attempted
                .last()
                .is_some_and(|a| valid.contains(a))
            {
                self.turn.active = None;
                self.turn.withdrawn = self.turn.attempted.pop();
                out.push(Effect::CancelAction { id });
            }
        }
        let agreed = next
            .actions
            .iter()
            .take(next.settled)
            .zip(&self.turn.intent.actions)
            .take_while(|(a, b)| a == b)
            .count();
        if is_final {
            self.turn.phase = Phase::Committed;
            if !self.turn.intent.actions.is_empty() {
                out.push(Effect::Preview {
                    actions: Vec::new(),
                });
            }
        } else if next.actions != self.turn.intent.actions {
            out.push(Effect::Preview {
                actions: next.actions.clone(),
            });
        }
        // There is only one replaceable queue, never a backlog of hypotheses.
        // A final binds the remaining actions. A live speculation for exactly
        // this text already includes the host state from completed early calls.
        self.turn.pending.clear();
        // After withdrawing an in-flight command, await the final before
        // retrying anything. Oscillating partials cannot keep redispatching.
        let count = if !is_final && self.turn.withdrawn.is_some() {
            0
        } else if !is_final {
            agreed
        } else if next.complete {
            next.actions.len()
        } else {
            next.settled
        };
        self.turn
            .pending
            .extend(next.actions.iter().take(count).cloned());
        self.turn.intent = next;
        if is_final && self.turn.plan.is_some() {
            let context_changed =
                self.turn.intent.complete || self.turn.pending.iter().any(|a| !self.duplicate(a));
            if context_changed {
                self.cancel_plan(out);
            } else {
                self.turn.pending.clear();
                self.stats.reused += 1;
                self.stats.rounds += 1;
                self.turn.rounds += 1;
                let plan = self.turn.plan.as_mut().unwrap();
                let held = std::mem::take(&mut plan.held);
                let completed = plan.completed.take();
                if !held.is_empty() {
                    self.reply(held, out);
                }
                if let Some(calls) = completed {
                    self.complete_plan(calls, out);
                }
                return;
            }
        }
        self.advance(out);
    }

    fn duplicate(&self, action: &Action) -> bool {
        if let Action::SnapWindow { app, .. } = action {
            // A left → right → left correction must still move the same app.
            self.turn
                .attempted
                .iter()
                .rev()
                .find(|a| matches!(a, Action::SnapWindow { app: previous, .. } if previous == app))
                == Some(action)
        } else {
            self.turn.attempted.contains(action)
        }
    }

    fn advance(&mut self, out: &mut Vec<Effect>) {
        if self.turn.active.is_some() || self.turn.plan.is_some() {
            return;
        }
        let early = self.turn.phase == Phase::Listening;
        if self.turn.failed {
            self.turn.pending.clear();
            if !early {
                self.summarize(out);
            }
            return;
        }
        while let Some(action) = self.turn.pending.pop_front() {
            if self.duplicate(&action) {
                self.stats.deduplicated += 1;
                continue;
            }
            if self.turn.withdrawn.as_ref() == Some(&action)
                && matches!(action, Action::OpenApp { .. } | Action::SnapWindow { .. })
            {
                // Cancellation retires the receipt, not a write already
                // accepted by the OS. A revised final must not replay it.
                let message = if matches!(action, Action::SnapWindow { .. }) {
                    "Placement interrupted. Check the window position before retrying."
                } else {
                    "Launch interrupted. Check whether the app opened before retrying."
                };
                out.push(Effect::Error {
                    message: message.into(),
                });
                self.finish(out);
                return;
            }
            if self.turn.attempted.len() + usize::from(self.turn.withdrawn.is_some()) >= MAX_ACTIONS
            {
                self.interrupt(out);
                out.push(Effect::Error {
                    message: "Action limit reached.".into(),
                });
                return;
            }
            self.turn.active_placement = match &action {
                Action::SnapWindow { app, .. } => {
                    self.turn.placement_source(intent::WindowRef::App(*app))
                }
                Action::Chrome {
                    mode: ChromeMode::Follow(_),
                } => self.turn.placement_source(intent::WindowRef::Chrome),
                _ => None,
            };
            if self.turn.intent.previous_app && self.turn.active_placement.is_none() {
                // A pronoun must never become a standalone app lookup.
                self.turn.intent.question = Some(intent::Question::WhichApp(None));
                self.summarize(out);
                return;
            }
            self.next_id += 1;
            // Even a withdrawn early operation may have changed the
            // desktop. A later revision cannot safely borrow the old app.
            self.turn.previous_window = None;
            self.turn.active = Some(self.next_id);
            self.turn.attempted.push(action.clone());
            self.stats.actions += 1;
            self.stats.early_actions += u64::from(early);
            out.push(Effect::Execute {
                id: self.next_id,
                action,
                early,
            });
            return;
        }
        if early {
            return;
        }
        if !self.online || self.turn.intent.complete {
            self.summarize(out);
        } else if self.turn.rounds == MAX_ROUNDS {
            self.model_error("Model round limit reached.".into(), out);
        } else {
            self.start_plan(false, out);
        }
    }

    fn start_plan(&mut self, speculative: bool, out: &mut Vec<Effect>) {
        self.next_id += 1;
        if speculative {
            self.turn.speculations += 1;
            self.stats.speculations += 1;
        } else {
            self.turn.rounds += 1;
            self.stats.rounds += 1;
        }
        self.turn.plan = Some(Plan {
            id: self.next_id,
            expected_launch: None,
            held: String::new(),
            bytes: 0,
            completed: None,
        });
        out.push(Effect::Plan {
            id: self.next_id,
            text: self.turn.text.clone(),
            speculative,
        });
    }

    fn complete_plan(&mut self, calls: Vec<Action>, out: &mut Vec<Effect>) {
        let plan = self.turn.plan.take().unwrap();
        // No follow-up inference is necessary for one validated launch.
        // The action still runs through normal host checks and cancellation.
        if plan.expected_launch.is_some() {
            self.turn.intent.complete = true;
            // This exact app was independently bound before the request,
            // and ModelDone verified the single matching launch.
            self.turn.intent.actions.clone_from(&calls);
        }
        self.turn.phrases.flush(out);
        if calls.is_empty() {
            if plan.bytes == 0 {
                self.parallel_window = None;
                self.summarize(out);
            } else {
                self.finish(out);
            }
        } else if calls.iter().all(|a| self.duplicate(a)) {
            self.stats.deduplicated += calls.len() as u64;
            self.summarize(out);
        } else {
            self.turn.pending.extend(calls);
            self.advance(out);
        }
    }

    fn cancel_plan(&mut self, out: &mut Vec<Effect>) {
        if let Some(plan) = self.turn.plan.take() {
            if self.turn.phase == Phase::Listening {
                self.turn.output_bytes -= plan.bytes;
            }
            if plan.completed.is_none() {
                out.push(Effect::CancelPlan { id: plan.id });
            }
        }
    }

    fn model_error(&mut self, error: String, out: &mut Vec<Effect>) {
        self.cancel_plan(out);
        if self.turn.phase == Phase::Listening {
            self.turn.speculative_failure = true;
        } else {
            self.parallel_window = None;
            out.push(Effect::Error { message: error });
            self.finish(out);
        }
    }

    fn reply(&mut self, text: String, out: &mut Vec<Effect>) {
        self.turn.phrases.append(&text);
        out.push(Effect::Reply { text });
        self.turn.phrases.ready(out);
    }

    fn summarize(&mut self, out: &mut Vec<Effect>) {
        // Publish a reference only once the final agrees with the host.
        // Exclude speculative, retracted, mixed-app and general model calls.
        let intent = &self.turn.intent;
        self.recent_window = self.turn.window_result().filter(|window| {
            intent.complete
                && intent.question.is_none()
                && !intent.actions.is_empty()
                && self.turn.withdrawn.is_none()
                && intent
                    .actions
                    .iter()
                    .chain(&self.turn.attempted)
                    .all(|a| intent::window_ref(a) == Some(window.target))
        });
        let mut response = self.turn.last_result.take().unwrap_or_default();
        // A preview receipt represents a simulation. A denied named window
        // must speak the same recovery steps as a denied built-in app.
        let movement = self.turn.attempted.last().is_some_and(|action| {
            matches!(
                action,
                Action::SnapWindow { .. } | Action::PlaceWindow { .. }
            ) && intent.actions.contains(action)
        });
        let clarification = !self.turn.failed
            && matches!(
                intent.question,
                Some(intent::Question::WhichApp(_) | intent::Question::Placement)
            );
        if let Some(hint) = self
            .movement_guidance()
            .filter(|_| movement || clarification)
        {
            let activated = self.limited
                && self.turn.failed
                && self.turn.withdrawn.is_none()
                && intent.complete
                && intent.actions == self.turn.attempted
                && matches!(
                    intent.actions.as_slice(),
                    [Action::OpenApp { app }, Action::SnapWindow { app: target, .. }]
                        if app == target && self.turn.confirmed_activation == Some(*app)
                );
            let text = if activated {
                format!("The app was activated, but I couldn’t move its window. {hint}")
            } else {
                hint.to_owned()
            };
            out.push(Effect::Reply { text: text.clone() });
            out.push(Effect::Speak { text });
            self.finish(out);
            return;
        }
        const EMPTY_WINDOWS: &str = "No visible app windows found.";
        let empty_inventory = response == EMPTY_WINDOWS;
        let populated = !response.is_empty() && !empty_inventory;
        // Only this fixed explanation may be spoken. The window list itself
        // stays in the panel, even when a separate image review is available.
        let visibility_hint = if self.mac_tools && empty_inventory && self.screen_review {
            "No visible app windows found. Ask “What am I looking at?” to review a screenshot before sharing it."
        } else if self.mac_tools && empty_inventory {
            "No visible app windows found. For images, open Check setup for Screen Recording and use a vision model."
        } else if self.screen_review {
            "I checked the window list without reading screen contents. Ask “What am I looking at?” to review a screenshot before sharing it."
        } else if self.mac_tools {
            "I checked window names and focus without reading screen contents. For images, open Check setup for Screen Recording and use a vision model."
        } else {
            "This checks window names and focus, without reading screen contents."
        };
        const INSPECT_HINT: &str = " Say “Inspect window one” to check available controls.";
        if !self.turn.failed {
            match self.turn.intent.question {
                Some(intent::Question::Help) => {
                    response = if self.limited && self.mac_tools {
                        "Launch only is on. I can open Calculator or Chrome and list visible windows by app name. Choose Live control in Session settings to move windows, type or press buttons."
                    } else if self.limited {
                        "Launch only is on. I can open apps and list windows. For moving windows, typing or pressing buttons, enable live desktop control with Accessibility."
                    } else if self.live {
                        "I can check open windows, launch and arrange supported apps, and ask before typing or pressing buttons. Try “List my windows” or “Open Calculator.”"
                    } else if self.mac_tools {
                        "Preview is on. I can show you the steps without changing your desktop. To try “Open Calculator” or “List my windows” for real, choose Launch only in Session settings."
                    } else {
                        "Preview is on. I can show you planned actions without changing your desktop. Try “Open Calculator.” In live control, ask “List my windows” to see visible apps."
                    }.into();
                    if self.live && self.mac_tools {
                        response.push_str(" I can open a Gmail sender search with approval.");
                        if !self.limited {
                            response
                                .push_str(" I can also find a supported desktop file by corner.");
                        }
                    }
                    if self.live && self.screen_review {
                        response.push_str(" Ask “What am I looking at?” to review a screenshot.");
                    }
                    if self.forecasts {
                        response.push_str(" I can check U.S. city forecasts.");
                    }
                    if self.online {
                        response
                            .push_str(" I can also answer questions and work on background tasks.");
                    }
                }
                Some(intent::Question::Visibility) if !self.live => {
                    response = if self.mac_tools {
                        "Preview is on. I haven’t read your desktop. Choose Launch only in Session settings, then ask “List my windows” to see app names. Reading screen contents requires a separate screenshot review."
                    } else {
                        "Preview is on. I haven’t read your desktop. In live control I can list visible windows and check focus. I can’t see screen contents."
                    }.into();
                }
                Some(intent::Question::Visibility) if populated => {
                    response = format!("{visibility_hint} {response}");
                    if !self.limited {
                        response.push_str(INSPECT_HINT);
                    }
                }
                Some(intent::Question::Visibility) if self.mac_tools && empty_inventory => {
                    response = visibility_hint.into();
                }
                Some(
                    intent::Question::WindowControls
                    | intent::Question::DesktopFile
                    | intent::Question::Minimize,
                ) if self.limited => {
                    response = self.launch_restriction().into();
                }
                Some(intent::Question::Chrome) if self.limited => {
                    response = "Ask me to open Chrome. Creating or arranging windows requires full live control.".into();
                }
                Some(intent::Question::Workspaces) if self.limited => {
                    response = "I can’t switch macOS Spaces or minimize windows in Launch only. I can open Chrome on this desktop.".into();
                }
                Some(intent::Question::Minimize) => {
                    response = "Choose one visible window. Say “List my windows”, then “Minimize window two” using its number.".into();
                }
                Some(intent::Question::WindowControls) => {
                    response = "Please specify one window or control. Try “Inspect window one” or “Click control two.”".into();
                }
                Some(intent::Question::Chrome) => {
                    response = "Ask me to open Chrome, open a new Chrome window, or open two new Chrome windows side by side.".into();
                }
                Some(intent::Question::Workspaces) => {
                    response = "I can’t switch macOS Spaces or minimize all apps. I can minimize one visible window or open two new Chrome windows side by side on this desktop.".into();
                }
                Some(intent::Question::DesktopFile) => {
                    response = "Name one corner of your desktop. For example, say “Open the file on the top right of my desktop.”".into();
                }
                Some(intent::Question::Screen) => {
                    response = if self.mac_tools && !self.live {
                        "Preview is on. Choose Launch only or Live control in Session settings to review a screenshot."
                    } else if self.mac_tools && !self.screen_review {
                        "Screen questions are off. Open Check setup for Screen Recording and choose a vision model in Session settings."
                    } else if self.mac_tools {
                        "I don’t watch your screen. Ask separately, “What am I looking at?” I’ll ask before taking or sharing a screenshot."
                    } else {
                        "Ask a separate screen question, like “What am I looking at?” I’ll ask before sharing a screenshot."
                    }.into();
                }
                Some(intent::Question::Point) => {
                    response = "Name one visible button by label or color, like “Click the blue button on my screen.” This needs full live control, private vision and separate approvals for the screenshot and button press.".into();
                }
                Some(intent::Question::Placement) if !self.live => {
                    response =
                        "Preview only. Give one app name and a position to preview a move.".into();
                }
                Some(intent::Question::Placement) => {
                    response = "Give one app name and a position, like “Move Calculator left.” Or say “List my windows” and choose a number.".into();
                }
                Some(intent::Question::WhichApp(layout)) => {
                    response = match self.turn.previous_window {
                        Some(WindowResult {
                            target: intent::WindowRef::App(app),
                            source: None,
                            ..
                        }) if self.turn.attempted.is_empty() => {
                            use rt_protocol::Layout;
                            let side = match layout {
                                Some(Layout::TopLeft) => Some("top left"),
                                Some(Layout::TopRight) => Some("top right"),
                                Some(Layout::BottomLeft) => Some("bottom left"),
                                Some(Layout::BottomRight) => Some("bottom right"),
                                Some(Layout::Left) => Some("left"),
                                Some(Layout::Right) => Some("right"),
                                Some(Layout::Maximize) | None => None,
                            };
                            let hint = match side {
                                Some(side) => {
                                    format!("If it’s visible, say “Move {app:?} to the {side}.”")
                                }
                                None => "Give the app name and position together.".into(),
                            };
                            format!("I couldn’t confirm {app:?}. Which app should I move? {hint}")
                        }
                        _ if self.live => "Which app should I move? Give its name and a position, or say “List my windows” and choose a number.".into(),
                        _ => "Which app should I move? Give its name and a position to preview the move.".into(),
                    };
                }
                _ => {}
            }
        }
        if !self.turn.failed && !self.online && !self.turn.intent.complete {
            if !response.is_empty() {
                response.push(' ');
            }
            response.push_str(if self.limited {
                "Launch only is on. Try “Open Chrome” or “List my windows”."
            } else if self.forecasts {
                "Try “Open Calculator” or “Weather in Austin tomorrow.” Connect a planner for general questions."
            } else {
                "Try a desktop command like “Open Calculator.” Connect a planner for general questions."
            });
        }
        if response.is_empty() {
            response.push_str("I didn't get a response.");
        }
        if let Some(action) = self.turn.intent.actions.iter().find(|a| {
            a.uses_window_session()
                || matches!(a, Action::DesktopFile { .. } | Action::Point { .. })
                || (matches!(a, Action::Look { .. }) && (self.turn.failed || !self.live))
        }) {
            // Name, number, inventory and diagnostic details are local to
            // the panel. A speech provider sees only a fixed status phrase.
            let spoken = match action {
                Action::Point { .. } if !self.live => "Preview only. No button was pressed.",
                Action::Point { .. } if self.limited => {
                    "Launch only is on. Pressing buttons needs full live control."
                }
                Action::Point { .. } if self.turn.failed => {
                    "I couldn’t confirm the button press. Check the panel."
                }
                Action::Point { .. } => "Pressed the approved button.",
                Action::Look { .. } if !self.live && self.mac_tools => {
                    "Preview is on. For a screenshot, choose Launch only or Live control in Session settings."
                }
                Action::Look { .. } if self.turn.failed && self.mac_tools && !self.screen_review => {
                    "Screen questions are off. Open Check setup for Screen Recording and choose a vision model in Session settings."
                }
                Action::Look { .. } if self.turn.failed => "I couldn’t check the screen.",
                Action::Look { .. } => "Preview only. No screenshot was shared.",
                Action::DesktopFile { .. } if self.turn.failed => {
                    "I couldn’t open that desktop file. Check the panel."
                }
                Action::DesktopFile { .. } if !self.live => "Preview only. No file was opened.",
                Action::DesktopFile { .. } => "Opened the desktop file.",
                Action::MinimizeWindow { .. } if self.limited => self.launch_restriction(),
                _ if self.turn.failed => {
                    "I couldn’t complete that window request. Check the panel."
                }
                Action::ListWindows if self.live && empty_inventory => {
                    if self.mac_tools && matches!(self.turn.intent.question, Some(intent::Question::Visibility)) {
                        visibility_hint
                    } else {
                        EMPTY_WINDOWS
                    }
                }
                _ if matches!(
                    self.turn.intent.question,
                    Some(intent::Question::Visibility)
                ) =>
                {
                    if self.live {
                        visibility_hint
                    } else if self.mac_tools {
                        "Preview is on. I haven’t read your desktop. Choose Launch only in Session settings and ask me to list your windows."
                    } else {
                        "Preview is on. I haven’t read your desktop. In live control I can list visible windows and check focus."
                    }
                }
                _ if !self.live => "Preview only. I haven’t accessed your windows.",
                Action::ListWindows if self.limited => {
                    "The visible windows are listed in the panel."
                }
                Action::ListWindows => {
                    "I listed the visible windows. Choose one by name or number."
                }
                Action::FocusWindow { .. } => "Focused that window.",
                Action::MinimizeWindow { .. } => "Minimized that window.",
                Action::InspectWindow { goal: None, .. } => {
                    "Check the panel for available controls."
                }
                Action::InspectWindow { goal: Some(_), .. } => {
                    "The result of your request is in the panel."
                }
                Action::PressControl { .. } => "Pressed that control.",
                _ => "Positioned that window.",
            };
            let mut speech = spoken.to_owned();
            if !self.turn.failed
                && self.live
                && !self.limited
                && populated
                && matches!(
                    self.turn.intent.question,
                    Some(intent::Question::Visibility)
                )
            {
                speech.push_str(INSPECT_HINT);
            }
            out.push(Effect::Reply { text: response });
            out.push(Effect::Speak { text: speech });
        } else {
            self.reply(response, out);
            self.turn.phrases.flush(out);
        }
        self.finish(out);
    }

    // Only a completed plan or a local summary can release the last phrase.
    // Stream errors also end the turn, but must discard any unfinished words.
    fn finish(&mut self, out: &mut Vec<Effect>) {
        if let Some(ParallelWindow::Received(result)) = self.parallel_window {
            self.recent_window = Some(result);
            self.parallel_window = None;
        }
        self.turn = Turn::default();
        out.push(Effect::Done);
    }

    fn interrupt(&mut self, out: &mut Vec<Effect>) {
        self.cancel_plan(out);
        self.parallel_window = None;
        self.recent_window = None;
        self.turn = Turn::default();
        out.push(Effect::Interrupted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_model_stream_never_flushes_a_partial_phrase() {
        let mut engine = Engine::new(true);
        engine.push(Input::SpeechStart, 0);
        let request = engine.push(
            Input::Transcript {
                text: "What is a comet?".into(),
                is_final: true,
            },
            1,
        );
        let [Effect::Plan { id, .. }] = request[..] else {
            panic!("expected committed plan");
        };
        let started = engine.push(
            Input::ModelText {
                id,
                text: "A small icy body. When it".into(),
            },
            2,
        );
        assert!(matches!(
            started.as_slice(),
            [Effect::Reply { .. }, Effect::Speak { text }] if text == "A small icy body."
        ));
        let failed = engine.push(
            Input::ModelError {
                id,
                error: "Lost planner stream.".into(),
            },
            3,
        );
        assert!(matches!(
            failed[..],
            [
                Effect::CancelPlan { .. },
                Effect::Error { .. },
                Effect::Done
            ]
        ));
        assert!(engine
            .push(Input::ModelDone { id, calls: vec![] }, 4)
            .is_empty());
    }
}
