//! Explicit server-owned tasks. Keep only a validated view in memory. Polling
//! can reconnect, but a mutation is never retried or rebased automatically.
use crate::remote::Server;
use reqwest::{header::IF_NONE_MATCH, Client, StatusCode};
use rt_tasks::{Item, Request};
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::{
    sync::{mpsc, oneshot, watch},
    time::{sleep_until, Instant},
};

// 24 tasks, 2 KiB input and 8 KiB output each, including worst-case JSON escaping.
const MAX_SNAPSHOT: usize = 1536 * 1024;
const STALE: &str = "Server tasks changed. Review the latest tasks before trying again.";
const OFFLINE: &str = "Waiting for the server task list. No request sent.";
const DISABLED: &str = "Server tasks disabled or server changed. Check the server and restart.";
const UNCERTAIN: &str = "Task result unknown. Check server tasks before trying again.";
type Outcome = Result<(), String>;
type View = (Vec<Item>, Option<String>);

pub(crate) struct RemoteTasks {
    pub snapshots: watch::Receiver<View>,
    pub status: watch::Receiver<&'static str>,
    commands: mpsc::Sender<Command>,
}

struct Command {
    request: Request,
    revision: String,
    reply: oneshot::Sender<Outcome>,
}

#[derive(Serialize)]
struct Change<'a> {
    revision: &'a str,
    request: &'a Request,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    instance: String,
    revision: String,
    items: Vec<Item>,
}

#[derive(Debug, PartialEq)]
enum Fault {
    Disabled,
    Stale,
    Rejected,
    Unavailable,
}

fn valid_tag(tag: &str) -> bool {
    tag.len() == 32
        && tag
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

impl RemoteTasks {
    pub fn start(server: Server) -> Result<Self, String> {
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(8))
            .build()
            .map_err(|_| "Cannot configure server tasks.")?;
        let (commands, inbox) = mpsc::channel(1);
        let (updates, snapshots) = watch::channel((Vec::new(), None));
        let (state, status) = watch::channel("connecting");
        let queue = Queue {
            client,
            endpoint: format!("{}/tasks", server.base),
            key: server.key,
            updates,
            state,
        };
        tokio::spawn(queue.run(inbox));
        Ok(Self {
            snapshots,
            status,
            commands,
        })
    }

    pub fn request(
        &self,
        request: Request,
        revision: Option<String>,
    ) -> Result<oneshot::Receiver<Outcome>, String> {
        let known = self.snapshots.borrow().1.clone().ok_or_else(|| {
            if *self.status.borrow() == "disabled" {
                DISABLED
            } else {
                OFFLINE
            }
        })?;
        // A voice submission has no on-screen item. All other requests must
        // name the exact view from which the user selected the item.
        if revision.as_ref() != Some(&known)
            && (revision.is_some() || !matches!(request, Request::Submit { .. }))
        {
            return Err(STALE.into());
        }
        match &request {
            Request::Submit { objective } => {
                if objective.trim().is_empty() || objective.len() > 2048 {
                    return Err("Enter a background task of 1 to 2048 bytes.".into());
                }
            }
            Request::Cancel { id } | Request::Forget { id } | Request::Retry { id } => {
                if !(1..(1_u64 << 53)).contains(id) {
                    return Err("Invalid server task ID.".into());
                }
            }
        }
        let (reply, result) = oneshot::channel();
        self.commands
            .try_send(Command {
                request,
                revision: known,
                reply,
            })
            .map_err(|_| "Server tasks busy or unavailable.")?;
        Ok(result)
    }
}

struct Queue {
    client: Client,
    endpoint: String,
    key: String,
    updates: watch::Sender<View>,
    state: watch::Sender<&'static str>,
}

impl Queue {
    async fn exchange(
        &self,
        revision: Option<&str>,
        change: Option<&Request>,
    ) -> Result<Option<Snapshot>, Fault> {
        let call = match (revision, change) {
            (Some(revision), Some(request)) => self
                .client
                .post(&self.endpoint)
                .json(&Change { revision, request }),
            (None, Some(_)) => return Err(Fault::Stale),
            (Some(tag), None) => self
                .client
                .get(&self.endpoint)
                .header(IF_NONE_MATCH, format!("\"{tag}\"")),
            (None, None) => self.client.get(&self.endpoint),
        };
        let mut response = call
            .bearer_auth(&self.key)
            .send()
            .await
            .map_err(|_| Fault::Unavailable)?;
        match response.status() {
            StatusCode::OK => (),
            StatusCode::NOT_MODIFIED if change.is_none() && revision.is_some() => return Ok(None),
            StatusCode::NOT_FOUND => return Err(Fault::Disabled),
            StatusCode::CONFLICT if change.is_some() => return Err(Fault::Stale),
            StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY if change.is_some() => {
                return Err(Fault::Rejected);
            }
            _ => return Err(Fault::Unavailable),
        }
        if response
            .content_length()
            .is_some_and(|n| n > MAX_SNAPSHOT as u64)
        {
            return Err(Fault::Unavailable);
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|_| Fault::Unavailable)? {
            if chunk.len() > MAX_SNAPSHOT - bytes.len() {
                return Err(Fault::Unavailable);
            }
            bytes.extend_from_slice(&chunk);
        }
        let data: Snapshot = serde_json::from_slice(&bytes).map_err(|_| Fault::Unavailable)?;
        if !valid_tag(&data.instance)
            || !valid_tag(&data.revision)
            || rt_tasks::validate_items(&data.items).is_err()
            || (change.is_some() && Some(data.revision.as_str()) == revision)
        {
            return Err(Fault::Unavailable);
        }
        Ok(Some(data))
    }

    fn status(&self, value: &'static str) {
        if value != "ready" {
            // Retain the last known display, but remove all authority to act.
            self.updates
                .send_if_modified(|(_, tag)| tag.take().is_some());
        }
        self.state.send_if_modified(|old| {
            let changed = *old != value;
            *old = value;
            changed
        });
    }

    async fn run(self, mut inbox: mpsc::Receiver<Command>) {
        let mut instance: Option<String> = None;
        let mut refresh = Instant::now();
        let mut backoff = 1;
        loop {
            let revision = self.updates.borrow().1.clone();
            let tag = revision.as_deref();
            // A command can preempt a slow GET. No POST can be interrupted
            // by another write and no queued command gets a newer revision.
            let (reply, result) = tokio::select! {
                biased;
                command = inbox.recv() => {
                    let Some(cmd) = command else { return };
                    if tag != Some(cmd.revision.as_str()) {
                        let _ = cmd.reply.send(Err(STALE.into()));
                        continue;
                    }
                    (Some(cmd.reply), self.exchange(tag, Some(&cmd.request)).await)
                }
                snapshot = async {
                    sleep_until(refresh).await;
                    self.exchange(tag, None).await
                } => (None, snapshot),
            };
            let (delay, outcome) = match result {
                Ok(snapshot) => {
                    if let Some(data) = snapshot {
                        if instance.as_ref().is_some_and(|id| *id != data.instance) {
                            // Different gateway, even if a forwarded address or
                            // task ID is reused. Require a new helper session.
                            self.status("disabled");
                            if let Some(reply) = reply {
                                let _ = reply.send(Err(UNCERTAIN.into()));
                            }
                            while let Some(cmd) = inbox.recv().await {
                                let _ = cmd.reply.send(Err(DISABLED.into()));
                            }
                            return;
                        }
                        instance = Some(data.instance);
                        if tag != Some(data.revision.as_str()) {
                            self.updates.send_replace((data.items, Some(data.revision)));
                        }
                    }
                    self.status("ready");
                    backoff = 1;
                    let active = self.updates.borrow().0.iter().any(Item::active);
                    (if active { 500 } else { 5000 }, Ok(()))
                }
                Err(Fault::Stale) => {
                    self.status("connecting");
                    (0, Err(STALE.into()))
                }
                Err(Fault::Rejected) => (
                    0,
                    Err("Server rejected the task. Check queue space and task details.".into()),
                ),
                Err(Fault::Disabled) => {
                    self.status("disabled");
                    (30_000, Err(DISABLED.into()))
                }
                Err(Fault::Unavailable) => {
                    self.status("unavailable");
                    let delay = 1000 * backoff;
                    backoff = (backoff * 2).min(16);
                    (delay, Err(UNCERTAIN.into()))
                }
            };
            refresh = Instant::now() + Duration::from_millis(delay);
            if let Some(reply) = reply {
                let _ = reply.send(outcome);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Bytes,
        http::{header::AUTHORIZATION, HeaderMap, Method},
        response::{IntoResponse, Response},
        routing::any,
        Json, Router,
    };
    use serde_json::{json, Value};
    use tokio::{net::TcpListener, time::timeout};

    const INSTANCE: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const FIRST: &str = "11111111111111111111111111111111";
    const SECOND: &str = "22222222222222222222222222222222";
    const LIMIT: Duration = Duration::from_secs(4);
    type Call = (Method, HeaderMap, Bytes, oneshot::Sender<Response>);

    struct Fixture {
        tasks: RemoteTasks,
        calls: mpsc::Receiver<Call>,
        server: tokio::task::JoinHandle<()>,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    fn snapshot(tag: &str) -> Value {
        json!({"instance": INSTANCE, "revision": tag, "items": [{
            "id": 7, "objective": "example", "updated_ms": 1,
            "output": "", "status": "running"
        }]})
    }

    fn submit() -> Request {
        Request::Submit {
            objective: "example".into(),
        }
    }

    impl Fixture {
        async fn start() -> Self {
            let (tx, calls) = mpsc::channel(4);
            let route = any(move |method: Method, headers: HeaderMap, body: Bytes| {
                let tx = tx.clone();
                async move {
                    let (reply, rx) = oneshot::channel();
                    tx.send((method, headers, body, reply)).await.unwrap();
                    rx.await.unwrap()
                }
            });
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}/v1", listener.local_addr().unwrap());
            let app = Router::new().route("/v1/tasks", route);
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let tasks = RemoteTasks::start(Server {
                base,
                key: "test-credentials".into(),
                model: "unused".into(),
                speech: String::new(),
            })
            .unwrap();
            Self {
                tasks,
                calls,
                server,
            }
        }

        async fn next(&mut self, method: Method) -> (HeaderMap, Bytes, oneshot::Sender<Response>) {
            let (actual, headers, body, reply) =
                timeout(LIMIT, self.calls.recv()).await.unwrap().unwrap();
            assert_eq!(actual, method);
            assert_eq!(headers[AUTHORIZATION], "Bearer test-credentials");
            (headers, body, reply)
        }

        async fn state(&mut self, expected: &str) {
            let check = self.tasks.status.wait_for(|value| *value == expected);
            assert_eq!(*timeout(LIMIT, check).await.unwrap().unwrap(), expected);
        }

        async fn ready(&mut self, tag: &str) {
            let (headers, _, reply) = self.next(Method::GET).await;
            assert!(!headers.contains_key(IF_NONE_MATCH));
            reply.send(Json(snapshot(tag)).into_response()).unwrap();
            self.state("ready").await;
            assert_eq!(self.tasks.snapshots.borrow().1.as_deref(), Some(tag));
        }
    }

    #[tokio::test]
    async fn writes_require_a_known_revision_and_never_rebase() {
        let mut f = Fixture::start().await;
        assert!(f.tasks.request(submit(), None).is_err());
        f.ready(FIRST).await;
        assert!(f.tasks.request(Request::Cancel { id: 7 }, None).is_err());
        assert!(f.tasks.request(submit(), Some(SECOND.into())).is_err());
        let result = f.tasks.request(submit(), None).unwrap();
        let (_, body, reply) = f.next(Method::POST).await;
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap(),
            json!({"revision": FIRST, "request": {"op": "submit", "objective": "example"}})
        );
        let queued = f.tasks.request(submit(), None).unwrap();
        reply.send(Json(snapshot(SECOND)).into_response()).unwrap();
        timeout(LIMIT, result).await.unwrap().unwrap().unwrap();
        assert_eq!(
            timeout(LIMIT, queued).await.unwrap().unwrap(),
            Err(STALE.into())
        );
        let (headers, _, reply) = f.next(Method::GET).await;
        assert_eq!(headers[IF_NONE_MATCH], format!("\"{SECOND}\""));
        reply
            .send(StatusCode::NOT_MODIFIED.into_response())
            .unwrap();
    }

    #[tokio::test]
    async fn conflict_refreshes_and_server_replacement_disables_mutations() {
        let mut f = Fixture::start().await;
        f.ready(FIRST).await;
        let result = f
            .tasks
            .request(Request::Cancel { id: 7 }, Some(FIRST.into()))
            .unwrap();
        let (_, _, reply) = f.next(Method::POST).await;
        reply.send(StatusCode::CONFLICT.into_response()).unwrap();
        assert_eq!(
            timeout(LIMIT, result).await.unwrap().unwrap(),
            Err(STALE.into())
        );
        let (headers, _, reply) = f.next(Method::GET).await;
        assert!(!headers.contains_key(IF_NONE_MATCH));
        let mut other = snapshot(SECOND);
        other["instance"] = json!("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
        other["items"][0]["id"] = json!(1);
        reply.send(Json(other).into_response()).unwrap();
        f.state("disabled").await;
        assert!(f.tasks.request(submit(), None).is_err());
        let cached = f.tasks.snapshots.borrow();
        assert!(cached.1.is_none());
        assert_eq!(json!(cached.0), snapshot(FIRST)["items"]);
    }

    #[tokio::test]
    async fn lost_receipt_only_retries_reads() {
        let mut f = Fixture::start().await;
        f.ready(FIRST).await;
        let result = f.tasks.request(submit(), None).unwrap();
        let (_, _, reply) = f.next(Method::POST).await;
        let mut malformed = snapshot(SECOND);
        malformed["items"][0]["output"] = json!("private server error");
        reply.send(Json(malformed).into_response()).unwrap();
        assert_eq!(
            timeout(LIMIT, result).await.unwrap().unwrap(),
            Err(UNCERTAIN.into())
        );
        f.state("unavailable").await;
        assert!(f.tasks.request(submit(), None).is_err());
        f.ready(SECOND).await;
    }
}
