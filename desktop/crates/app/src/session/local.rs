//! Locally resolved questions. A forecast has no planner or desktop tools.
//! A sender search needs its own single-use consent, independent of speech.
use super::*;
use crate::{
    mail_intent, parallel, weather,
    weather_intent::{self, Request},
};

#[derive(Debug)]
pub(super) enum Query {
    Weather(Request),
    Mail {
        sender: String,
        forecast: Option<Request>,
    },
    RefuseMail,
    RefuseMixed,
    ClarifyDesktop,
    OfflineQuestion,
}

fn split(text: &str) -> Option<(&str, Request)> {
    if text.len() > 768 || text.contains(char::is_control) {
        return None;
    }
    for pair in parallel::clauses(text) {
        if let Some(q) = weather_intent::parse(pair.second) {
            return Some((pair.first, q));
        }
    }
    None
}

type Route = (Option<Vec<Action>>, Query);

fn mail_route(text: &str, sender: String, forecast: Option<Request>) -> Route {
    // A plain Chrome activation is separate from navigation. Neither
    // mentioning Chrome nor asking for Gmail grants that first action.
    let launch = parallel::mail_chrome_request(text).then(|| {
        vec![Action::Chrome {
            mode: rt_protocol::ChromeMode::Open,
        }]
    });
    (launch, Query::Mail { sender, forecast })
}

pub(super) fn confirms_mail_launch(text: &str) -> bool {
    matches!(route(text), Some((Some(_), Query::Mail { .. })))
}

fn route(text: &str) -> Option<Route> {
    if let Some(q) = weather_intent::parse(text) {
        return Some((None, Query::Weather(q)));
    }
    if let Some(sender) = mail_intent::parse(text) {
        return Some(mail_route(text, sender, None));
    }
    if weather_intent::sensitive(text) {
        if let Some((prefix, forecast @ Request::Forecast { .. })) = split(text) {
            if let Some(sender) = mail_intent::parse(prefix) {
                return Some(mail_route(prefix, sender, Some(forecast)));
            }
            if let Some(action) = parallel::desktop(prefix) {
                return Some((Some(action), Query::Weather(forecast)));
            }
        }
        // Only on a final transcript. Both the forecast and the second,
        // explicit command must stand alone, even when speech was revised.
        if text.len() <= 768 && !text.contains(char::is_control) {
            for pair in parallel::clauses(text).filter(|pair| pair.explicit) {
                let Some(forecast @ Request::Forecast { .. }) = weather_intent::parse(pair.first)
                else {
                    continue;
                };
                if let Some(sender) = mail_intent::parse(pair.second) {
                    return Some((
                        None,
                        Query::Mail {
                            sender,
                            forecast: Some(forecast),
                        },
                    ));
                }
                let command = pair.second.strip_suffix(['.', '!']).unwrap_or(pair.second);
                if let Some(action) = parallel::desktop(command) {
                    return Some((Some(action), Query::Weather(forecast)));
                }
            }
        }
    }
    if mail_intent::sensitive(text) {
        return Some((None, Query::RefuseMail));
    }
    if weather_intent::sensitive(text) {
        let lower = text.to_ascii_lowercase();
        let mut words = lower
            .split(|c: char| !c.is_alphabetic())
            .filter(|w| !w.is_empty());
        let mixed = words.clone().any(|w| {
            matches!(
                w,
                "open" | "launch" | "start" | "click" | "close" | "move" | "type" | "search"
            )
        });
        if !mixed
            && (matches!(
                words.clone().next(),
                Some(
                    "explain"
                        | "define"
                        | "write"
                        | "describe"
                        | "translate"
                        | "summarize"
                        | "compare"
                )
            ) || (!words.clone().any(|w| w == "weather")
                && words.clone().any(|w| {
                    matches!(
                        w,
                        "sales"
                            | "earnings"
                            | "stock"
                            | "market"
                            | "revenue"
                            | "financial"
                            | "economy"
                            | "business"
                            | "budget"
                            | "demand"
                            | "profit"
                    )
                })))
        {
            return None;
        }
        // Never execute half a mixed browser instruction, or let a general
        // planner guess current conditions when the time/place was ambiguous.
        if mixed
            || words.any(|w| {
                matches!(
                    w,
                    "check"
                        | "today"
                        | "tomorrow"
                        | "tonight"
                        | "weekend"
                        | "current"
                        | "now"
                        | "look"
                        | "next"
                        | "near"
                        | "around"
                        | "my"
                        | "here"
                        | "outside"
                        | "in"
                        | "at"
                        | "for"
                )
            })
        {
            return Some((None, Query::RefuseMixed));
        }
    }
    None
}

pub(super) struct Forecast {
    pub(super) id: u64,
    wire_id: u64,
    start: Instant,
    work: JoinHandle<()>,
}
impl Drop for Forecast {
    fn drop(&mut self) {
        self.work.abort();
    }
}

impl Forecast {
    fn update(&self, status: &str, detail: &str) -> Value {
        json!({"type":"action","id":self.wire_id,"action":{"kind":"forecast"},
            "early":false,"status":status,"detail":detail,"ms":self.start.elapsed().as_millis()})
    }
}

pub(super) struct Mail {
    pub(super) id: u64,
    sender: String,
    pub(super) start: Instant,
    pub(super) cancelled: Arc<AtomicBool>,
    pub(super) work: Option<JoinHandle<()>>,
}

impl Drop for Mail {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        if let Some(handle) = &self.work {
            handle.abort();
        }
    }
}

impl Mail {
    fn update(&self, status: &str, detail: &str) -> Value {
        let mut action = json!({"kind":"gmail_search"});
        if status == "approval" {
            action["text"] = json!(format!("From: {}", self.sender));
        }
        json!({"type":"action","id":self.id,"action":action,"early":false,
            "status":status,"detail":detail,"ms":self.start.elapsed().as_millis()})
    }
    fn expired(&self) -> bool {
        self.start.elapsed() >= Duration::from_secs(45)
    }
}

impl Session {
    pub(super) fn route_local(&mut self, text: &str, done: bool, mail_only: bool) -> bool {
        let pending = self
            .pending_city
            .filter(|(start, _)| start.elapsed() < Duration::from_secs(30));
        if done || pending.is_none() {
            self.pending_city = None;
        }
        if text.len() > rt_engine::MAX_INPUT_BYTES
            || rt_engine::stop_phrase(text).is_some()
            || (!mail_only && self.engine.is_dictation(text))
        {
            return false;
        }
        let mail = mail_only || mail_intent::sensitive(text);
        let weather = weather_intent::sensitive(text)
            || (!done && self.turn.voice && weather_intent::clipped_voice(text));
        if !mail && !weather && pending.is_none() {
            return false;
        }
        if !done {
            // A partial can include a sender name. Revoke the previous
            // speculation without sharing the revised command with chat.
            // Preserve only an already-running, identical launch before a
            // recognizable question. Never initiate a new one here.
            self.turn.withhold_speculation = true;
            let retained = self
                .active
                .as_ref()
                .filter(|op| op.early && op.work.is_some() && weather && !mail)
                .and_then(|op| {
                    split(text)
                        .or_else(|| {
                            let word = text.split_whitespace().next_back()?.to_ascii_lowercase();
                            let suffix = match word.as_str() {
                                "weath" => "er",
                                "weathe" => "r",
                                "foreca" => "st",
                                "forecas" => "t",
                                _ => return None,
                            };
                            let completed = format!("{}{suffix}", text.trim_end());
                            let (prefix, req) = split(&completed)?;
                            Some((text.trim_start().get(..prefix.len())?, req))
                        })
                        .filter(|(prefix, _)| {
                            parallel::desktop(prefix)
                                .is_some_and(|steps| steps.contains(&op.action))
                        })
                })
                .map(|(prefix, _)| prefix)
                .unwrap_or_default();
            self.drive(Input::Transcript {
                text: retained.to_owned(),
                is_final: false,
            });
            return true;
        }
        let followup = pending.and_then(|(_, when)| weather_intent::city_reply(text, when));
        let (launch, query) = if mail_only {
            route(text)
                .filter(|(_, q)| matches!(q, Query::Mail { .. }))
                .unwrap_or((None, Query::RefuseMail))
        } else {
            let Some(route) = followup
                .map(|q| (None, Query::Weather(q)))
                .or_else(|| route(text))
            else {
                return false;
            };
            route
        };
        if let Some(action) = launch {
            self.start_sequence(action);
        }
        self.turn.results.clear();
        self.turn.local = Some(query);
        self.drive(Input::LocalQuestion);
        true
    }

    pub(super) fn local_question(&mut self, id: u64) {
        if self.stop_pending() || !self.controller_live() {
            return;
        }
        self.turn.results.clear();
        self.controls = None;
        let Some(query) = self.turn.local.take() else {
            return;
        };
        let reply = match query {
            Query::Weather(req) => return self.forecast(id,req),
            Query::Mail { sender, forecast } => {
                let guidance = self.offer_mail(sender, forecast.is_some());
                if let Some(req) = forecast {
                    return self.forecast(id,req);
                }
                guidance
            }
            Query::RefuseMail => "I can prepare a Gmail sender search in Chrome. Ask me to find the latest email from a name or address. I can’t read or send mail.",
            Query::RefuseMixed => "I couldn’t separate that forecast request. Try “Check the weather in Austin this weekend.”",
            Query::ClarifyDesktop => "Please ask for the window action and the question separately. I couldn't verify both parts.",
            Query::OfflineQuestion => "Check Desktop actions for the window request. Connect a conversation model to answer the question.",
        };
        self.drive(Input::LocalAnswer {
            id,
            text: reply.into(),
            speech: None,
        });
    }

    fn forecast(&mut self, id: u64, req: Request) {
        if self.stop_pending() || !self.controller_live() {
            return;
        }
        if !self.cfg.forecasts {
            return self.drive(Input::LocalAnswer {
                id,
                text: "Online forecasts are off for this session.".into(),
                speech: None,
            });
        }
        let Request::Forecast { place, when } = req else {
            let guidance = if let Request::MissingPlace(when) = req {
                self.pending_city = Some((Instant::now(), when));
                "Which U.S. city? Say a city like Austin, or Texas for a three-city sample."
            } else {
                "I can check supported U.S. cities today, tomorrow or this weekend. Try “Weather in Austin tomorrow.”"
            };
            return self.drive(Input::LocalAnswer {
                id,
                text: guidance.into(),
                speech: None,
            });
        };
        let Some(wire_id) = Operation::next_wire_id() else {
            return self.disconnect();
        };
        let tx = self.tx.clone();
        let start = Instant::now();
        let work = self.cfg.lifetime.spawn(async move {
            let answer =
                tokio::time::timeout(Duration::from_secs(7), weather::answer(&place, when)).await;
            let (text, speech, available) = match answer {
                Ok(answer) => (answer.text, answer.speech, answer.available),
                Err(_) => (
                    "The National Weather Service request timed out.".to_string(),
                    None,
                    false,
                ),
            };
            let _ = tx
                .send(Event::LocalAnswer {
                    id,
                    text,
                    speech,
                    available,
                })
                .await;
        });
        let job = Forecast {
            id,
            wire_id,
            start,
            work,
        };
        let status = job.update(
            "running",
            "Checking the National Weather Service using public city coordinates.",
        );
        self.turn.forecast = Some(job);
        self.emit(status);
    }

    pub(super) fn complete_forecast(
        &mut self,
        id: u64,
        text: String,
        speech: Option<String>,
        available: bool,
    ) {
        let Some(job) = self.turn.forecast.take_if(|q| q.id == id) else {
            return;
        };
        self.emit(if available {
            job.update("done", "Forecast from the National Weather Service.")
        } else {
            job.update("failed", "No current forecast was available.")
        });
        self.drive(Input::LocalAnswer { id, text, speech });
    }

    pub(super) fn cancel_forecast(&mut self) {
        if let Some(job) = self.turn.forecast.take() {
            self.emit(job.update("cancelled", "Stopped checking the forecast."));
        }
    }

    fn offer_mail(&mut self, sender: String, with_forecast: bool) -> &'static str {
        if self.mail.is_some() {
            return "A Gmail search is already in progress.";
        }
        let Some(id) = Operation::next_wire_id() else {
            self.disconnect();
            return "";
        };
        let Some(cancelled) = self.cfg.begin_operation() else {
            return "";
        };
        let mail = Mail {
            id,
            sender,
            start: Instant::now(),
            cancelled,
            work: None,
        };
        if !self.cfg.live {
            let detail =
                "Preview only. This would ask before opening a Gmail sender search in Chrome.";
            self.emit(mail.update("done", detail));
            return detail;
        }
        if !cfg!(any(test, target_os = "macos")) {
            let detail = "Gmail sender search requires the Mac app.";
            self.emit(mail.update("failed", detail));
            return detail;
        }
        let review = mail.update("approval","Open mail.google.com in Chrome using its first signed-in Google account. The sender goes to Gmail and may appear in browser history. Check the matching messages yourself. No message will be read or sent by the assistant.");
        self.mail = Some(mail);
        self.emit(review);
        // Chrome can cover the panel. In mixed turns the reply belongs to
        // the forecast, so announce the posted review separately, once.
        // No sender, search terms or host details go to speech or history.
        if with_forecast
            && self.turn.voice
            && self.tts
            && self.controller_live()
            && !self.stop_pending()
        {
            self.speak("Review the search in the panel.".into());
        }
        "Review the Gmail search in the panel. I can open the search results, but I can't verify which message is newest."
    }

    pub(super) fn expire_mail(&mut self) {
        if let Some(mail) = self.mail.take_if(|m| m.work.is_none() && m.expired()) {
            self.emit(mail.update("cancelled", "Search approval expired."));
        }
    }

    pub(super) fn cancel_mail(&mut self) {
        if let Some(mail) = self.mail.take() {
            let detail = if mail.work.is_some() {
                "Stopped waiting. A request sent to Chrome may finish."
            } else {
                "Search approval cancelled."
            };
            let update = mail.update("cancelled", detail);
            drop(mail);
            self.emit(update);
        }
    }

    pub(super) fn review_mail(&mut self, allow: bool) {
        self.expire_mail();
        if !self.cfg.live || self.stop_pending() || !self.controller_live() {
            return;
        }
        let Some(mail) = self.mail.as_mut().filter(|m| m.work.is_none()) else {
            return;
        };
        if !allow {
            return self.cancel_mail();
        }
        let id = mail.id;
        let sender = mail.sender.clone();
        let cancelled = mail.cancelled.clone();
        let gate = self.cfg.lifetime.host.clone();
        let heartbeat = self.heartbeat.clone();
        let tx = self.tx.clone();
        let update = mail.update(
            "running",
            "Asking Chrome to open the approved Gmail search.",
        );
        mail.work = Some(self.cfg.lifetime.spawn(async move {
            let attempt = async {
                let _permit = gate.acquire().await.map_err(|_| "Host unavailable.")?;
                if cancelled.load(Ordering::Acquire) || heartbeat.expired() {
                    return Err("Gmail search cancelled.".into());
                }
                navigate(&sender).await
            };
            let result = tokio::time::timeout(Duration::from_secs(6), attempt)
                .await
                .unwrap_or_else(|_| {
                    Err("Chrome did not confirm the request. Check before retrying.".into())
                });
            let _ = tx.send(Event::MailOpened { id, result }).await;
        }));
        self.emit(update);
    }

    pub(super) fn complete_mail(&mut self, id: u64, result: Result<String, String>) {
        if let Some(mail) = self
            .mail
            .take_if(|m| m.id == id && m.work.is_some() && !m.cancelled.load(Ordering::Acquire))
        {
            let status = if result.is_ok() { "done" } else { "failed" };
            self.emit(mail.update(status, &result.unwrap_or_else(|err| err)));
        }
    }
}

#[cfg(any(test, not(target_os = "macos")))]
async fn navigate(_sender: &str) -> Result<String, String> {
    Err("Opening this search requires the packaged Mac app.".into())
}

#[cfg(all(not(test), target_os = "macos"))]
async fn navigate(sender: &str) -> Result<String, String> {
    use std::{env, process::Stdio};
    use tokio::{io::AsyncWriteExt, process::Command};
    let helper = env::current_exe().map_err(|_| "Cannot locate this app.")?;
    let contents = helper
        .parent()
        .and_then(|p| p.parent())
        .filter(|_| helper.ends_with("Contents/Helpers/realtime-desktop"))
        .ok_or("Use the packaged Mac app for a Gmail search.")?;
    // Keep the sender out of arguments, environment, logs and the planner.
    let mut child = Command::new(contents.join("MacOS/RealtimeDesktop"))
        .arg("--reviewed-mail")
        .env_clear()
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "Could not start a Gmail search.")?;
    let mut pipe = child.stdin.take().ok_or("No private search pipe.")?;
    pipe.write_all(sender.as_bytes())
        .await
        .map_err(|_| "Could not deliver the search.")?;
    drop(pipe);
    match child
        .wait()
        .await
        .map_err(|_| "Could not verify the launch request.")?
        .code()
    {
        Some(0) => Ok(
            "Chrome accepted the Gmail search. Check the results for the latest message.".into(),
        ),
        Some(2) => Err("Install signed Google Chrome in Applications.".into()),
        Some(3) => Err("Unlock the Mac and try again.".into()),
        _ => Err("Could not confirm Gmail navigation. Check Chrome before retrying.".into()),
    }
}
