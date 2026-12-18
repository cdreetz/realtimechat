//! Authenticated task routes. The queue owns persistence and attempts. A
//! revision belongs to one published view and is never a task identifier.
use super::{Provider, Shared};
use axum::{
    body::Bytes,
    extract::{rejection::JsonRejection, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use rt_tasks::{Attempt, Item, Request, Tasks};
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::{watch, Mutex, Semaphore};

pub(super) struct Jobs {
    board: Arc<Mutex<Board>>,
    writer: watch::Receiver<Vec<Item>>,
}

struct Board {
    tasks: Tasks,
    snapshot: Snapshot,
    body: Bytes,
}

#[derive(Serialize)]
struct Snapshot {
    instance: String,
    revision: String,
    items: Vec<Item>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Change {
    revision: String,
    request: Request,
}

fn nonce() -> String {
    format!("{:032x}", rand::random::<u128>())
}

pub(super) fn start(
    path: PathBuf,
    worker: Provider,
    slots: Arc<Semaphore>,
) -> Result<Jobs, String> {
    let provider = Arc::new(worker);
    let route = Some((provider.base.as_str(), provider.model.as_str()));
    let backend = provider.clone();
    let tasks = Tasks::open_with(path, route, move |objective: String, attempt: Attempt| {
        let worker = backend.clone();
        let slots = slots.clone();
        async move {
            // Share capacity with non-streaming worker requests. No slot
            // is consumed by persistence, polling, or a waiting objective.
            let _permit = attempt
                .while_active(async {
                    slots
                        .acquire_owned()
                        .await
                        .map_err(|_| "Worker unavailable.".to_owned())
                })
                .await?;
            if attempt.cancelled() {
                return Err("Background task cancelled.".into());
            }
            rt_tasks::work(
                &worker.client,
                &worker.base,
                worker.key.as_deref(),
                &worker.model,
                objective,
                &attempt,
            )
            .await
        }
    })?;
    Jobs::new(tasks)
}

fn status(code: StatusCode) -> Response {
    (code, [(header::CACHE_CONTROL, "no-store")]).into_response()
}

impl Board {
    fn refresh(&mut self, force: bool) -> Result<(), StatusCode> {
        let changed = self
            .tasks
            .snapshots
            .has_changed()
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
        if !changed && !force {
            return Ok(());
        }
        let items = {
            let latest = self.tasks.snapshots.borrow_and_update();
            // The queue may publish the same recovered state on startup.
            if !force && *latest == self.snapshot.items {
                return Ok(());
            }
            latest.clone()
        };
        let next = Snapshot {
            instance: self.snapshot.instance.clone(),
            revision: nonce(),
            items,
        };
        self.body = serde_json::to_vec(&next)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
            .into();
        self.snapshot = next;
        Ok(())
    }

    fn response(&self, headers: Option<&HeaderMap>) -> Response {
        let tag = format!("\"{}\"", self.snapshot.revision);
        let unchanged = headers.is_some_and(|headers| {
            headers
                .get_all(header::IF_NONE_MATCH)
                .iter()
                .filter_map(|value| value.to_str().ok())
                .flat_map(|value| value.split(','))
                .map(str::trim)
                .any(|s| s == "*" || s.strip_prefix("W/").unwrap_or(s) == tag)
        });
        let common = [
            (header::ETAG, tag.as_str()),
            (header::CACHE_CONTROL, "no-store"),
        ];
        if unchanged {
            (StatusCode::NOT_MODIFIED, common).into_response()
        } else {
            (
                common,
                [(header::CONTENT_TYPE, "application/json")],
                self.body.clone(),
            )
                .into_response()
        }
    }
}

impl Jobs {
    fn new(mut tasks: Tasks) -> Result<Self, String> {
        let snapshot = Snapshot {
            instance: nonce(),
            revision: nonce(),
            items: tasks.snapshots.borrow_and_update().clone(),
        };
        let body = serde_json::to_vec(&snapshot).map_err(|_| "Cannot encode tasks.")?;
        Ok(Self {
            writer: tasks.snapshots.clone(),
            board: Arc::new(Mutex::new(Board {
                tasks,
                snapshot,
                body: body.into(),
            })),
        })
    }

    // Only the durable writer owns a sender. Check closure without waiting
    // for the board lock held by a POST during fsync or copying any items.
    pub(super) fn available(&self) -> bool {
        self.writer.has_changed().is_ok()
    }

    async fn read(&self, headers: &HeaderMap) -> Response {
        let mut board = self.board.lock().await;
        match board.refresh(false) {
            Ok(()) => board.response(Some(headers)),
            Err(code) => status(code),
        }
    }

    async fn apply(&self, change: Change) -> Response {
        if change.revision.len() != 32
            || !change
                .revision
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return status(StatusCode::BAD_REQUEST);
        }
        // Only admitted writes outlive the HTTP request. Keep one lock
        // from comparison through publication so a duplicate cannot cross
        // fsync, or an earlier cancel attach to a retried logical task ID.
        let mut board = self.board.clone().lock_owned().await;
        if let Err(code) = board.refresh(false) {
            return status(code);
        }
        if board.snapshot.revision != change.revision {
            return status(StatusCode::CONFLICT);
        }
        let Ok(ack) = board.tasks.request(change.request) else {
            return status(StatusCode::SERVICE_UNAVAILABLE);
        };
        // No await between enqueue and transferring the guard. A dropped
        // JoinHandle detaches this one finalizer rather than cancelling it.
        tokio::spawn(async move {
            let Ok(outcome) = ack.await else {
                return status(StatusCode::SERVICE_UNAVAILABLE);
            };
            if let Err(code) = board.refresh(outcome.is_ok()) {
                return status(code);
            }
            if outcome.is_ok() {
                board.response(None)
            } else if board.snapshot.revision != change.revision {
                status(StatusCode::CONFLICT)
            } else {
                // Never forward storage diagnostics or user-supplied text.
                status(StatusCode::UNPROCESSABLE_ENTITY)
            }
        })
        .await
        .unwrap_or_else(|_| status(StatusCode::SERVICE_UNAVAILABLE))
    }
}

pub(super) async fn list(State(service): State<Shared>, headers: HeaderMap) -> Response {
    match &service.jobs {
        Some(jobs) => jobs.read(&headers).await,
        None => status(StatusCode::NOT_FOUND),
    }
}

pub(super) async fn change(
    State(service): State<Shared>,
    payload: Result<Json<Change>, JsonRejection>,
) -> Response {
    let Some(jobs) = &service.jobs else {
        return status(StatusCode::NOT_FOUND);
    };
    match payload {
        Ok(Json(change)) => jobs.apply(change).await,
        Err(_) => status(StatusCode::BAD_REQUEST),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use serde_json::{json, Value};
    use tokio::{
        sync::Notify,
        time::{timeout, Duration},
    };

    struct Directory(PathBuf);

    impl Directory {
        fn new() -> Self {
            Self(std::env::temp_dir().join(format!("gateway-jobs-{}", nonce())))
        }

        fn jobs(&self, done: Arc<Notify>) -> Jobs {
            let tasks = Tasks::open_with(self.0.clone(), None, move |_, _| {
                let signal = done.clone();
                async move {
                    signal.notified().await;
                    Ok("complete".into())
                }
            })
            .unwrap();
            Jobs::new(tasks).unwrap()
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    async fn snapshot(response: Response) -> Value {
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
        let tag = response.headers()[header::ETAG].to_owned();
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        let result: Value = serde_json::from_slice(&body).unwrap();
        for field in ["instance", "revision"] {
            let value = result[field].as_str().unwrap();
            assert_eq!(value.len(), 32);
            assert!(u128::from_str_radix(value, 16).is_ok());
        }
        assert_eq!(tag.to_str().unwrap(), result["revision"].to_string());
        result
    }

    fn edit(state: &Value, request: Request) -> Change {
        Change {
            revision: state["revision"].as_str().unwrap().into(),
            request,
        }
    }

    fn submit(state: &Value) -> Change {
        edit(
            state,
            Request::Submit {
                objective: "test".into(),
            },
        )
    }

    #[tokio::test]
    async fn lost_http_response_cannot_replay_a_submission() {
        let dir = Directory::new();
        let jobs = dir.jobs(Arc::new(Notify::new()));
        let before = snapshot(jobs.read(&HeaderMap::new()).await).await;
        {
            // The current-thread runtime cannot finish persistence in this
            // poll. Simulate dropping the HTTP future after queue admission.
            let mut abandoned = Box::pin(jobs.apply(submit(&before)));
            assert!(futures_util::poll!(abandoned.as_mut()).is_pending());
        }
        let replay = jobs.apply(submit(&before)).await;
        assert_eq!(replay.status(), StatusCode::CONFLICT);
        assert_eq!(replay.headers()[header::CACHE_CONTROL], "no-store");
        let after = snapshot(jobs.read(&HeaderMap::new()).await).await;
        assert_eq!(after["instance"], before["instance"]);
        assert_ne!(after["revision"], before["revision"]);
        assert_eq!(after["items"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn concurrent_writers_and_old_cancellation_cannot_target_retry() {
        let dir = Directory::new();
        let jobs = dir.jobs(Arc::new(Notify::new()));
        let empty = snapshot(jobs.read(&HeaderMap::new()).await).await;
        let (one, two) = tokio::join!(jobs.apply(submit(&empty)), jobs.apply(submit(&empty)));
        let (accepted, stale) = if one.status().is_success() {
            (one, two)
        } else {
            (two, one)
        };
        assert_eq!(stale.status(), StatusCode::CONFLICT);
        let first = snapshot(accepted).await;
        let cancel = || edit(&first, Request::Cancel { id: 1 });
        let cancelled = snapshot(jobs.apply(cancel()).await).await;
        assert_eq!(cancelled["items"][0]["status"], "cancelled");
        let retried = snapshot(jobs.apply(edit(&cancelled, Request::Retry { id: 1 })).await).await;
        assert_ne!(retried["revision"], first["revision"]);
        assert_eq!(jobs.apply(cancel()).await.status(), StatusCode::CONFLICT);
        let after = snapshot(jobs.read(&HeaderMap::new()).await).await;
        assert_eq!(after, retried);
        assert_eq!(after["items"][0]["status"], "running");
    }

    #[tokio::test]
    async fn cancelling_a_stalled_review_releases_the_shared_worker_slot() {
        use crate::Capacity;
        use tokio::{
            io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
            net::{TcpListener, TcpStream},
        };

        async fn receive(listener: &TcpListener, messages: usize) -> TcpStream {
            let (socket, _) = listener.accept().await.unwrap();
            let mut request = BufReader::new(socket);
            let mut length = 0;
            loop {
                let mut line = String::new();
                assert_ne!(request.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                if let Some(size) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = size.trim().parse::<usize>().unwrap();
                }
            }
            assert!((1..4096).contains(&length));
            let mut bytes = vec![0; length];
            request.read_exact(&mut bytes).await.unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["stream"], false);
            assert_eq!(body["messages"].as_array().unwrap().len(), messages);
            request.into_inner()
        }

        timeout(Duration::from_secs(5), async {
            let dir = Directory::new();
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}/v1", listener.local_addr().unwrap());
            let worker = Provider::new(&base, None, "fixture".into(), None).unwrap();
            let pool = Capacity::new(Duration::from_secs(5));
            let _other = pool.admit(false).await.unwrap();
            let jobs = start(dir.0.clone(), worker, pool.workers.clone()).unwrap();
            let empty = snapshot(jobs.read(&HeaderMap::new()).await).await;
            let running = snapshot(jobs.apply(submit(&empty)).await).await;
            let mut draft = receive(&listener, 2).await;
            let answer = r#"{"choices":[{"message":{"content":"draft"},"finish_reason":"stop"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{answer}",
                answer.len()
            );
            draft.write_all(response.as_bytes()).await.unwrap();
            drop(draft);
            let mut review = receive(&listener, 4).await;
            review
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4096\r\n\r\n{")
                .await
                .unwrap();
            let mut waiter = Box::pin(pool.admit(false));
            assert!(futures_util::poll!(waiter.as_mut()).is_pending());
            let _foreground = pool.admit(true).await.unwrap();
            let cancelled =
                snapshot(jobs.apply(edit(&running, Request::Cancel { id: 1 })).await).await;
            assert_eq!(cancelled["items"][0]["status"], "cancelled");
            assert_eq!(cancelled["items"][0]["output"], "");
            let _admitted = waiter.await.unwrap();
            // Wait for the real upstream TCP close, not just a freed permit.
            let kind = review.read_u8().await.unwrap_err().kind();
            assert!(matches!(
                kind,
                std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::ConnectionReset
            ));
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn failed_save_disables_health_and_rejects_cached_reads_and_writes() {
        let dir = Directory::new();
        let jobs = dir.jobs(Arc::new(Notify::new()));
        let before = snapshot(jobs.read(&HeaderMap::new()).await).await;
        let running = snapshot(jobs.apply(submit(&before)).await).await;
        let store = dir.0.join("tasks.json");
        let committed = std::fs::read(&store).unwrap();
        {
            let _guard = jobs.board.lock().await;
            assert!(jobs.available());
        }
        // A directory at the temporary path forces the next commit to fail
        // even on a host running the test as root.
        std::fs::create_dir(dir.0.join("tasks.tmp")).unwrap();
        let cancel = || edit(&running, Request::Cancel { id: 1 });
        let failed = jobs.apply(cancel()).await;
        assert_eq!(failed.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(!jobs.available());
        assert_eq!(std::fs::read(store).unwrap(), committed);
        let mut headers = HeaderMap::new();
        headers.insert(
            header::IF_NONE_MATCH,
            running["revision"].to_string().parse().unwrap(),
        );
        for response in [
            failed,
            jobs.read(&headers).await,
            jobs.apply(cancel()).await,
        ] {
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
            assert!(to_bytes(response.into_body(), 0).await.unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn completion_changes_etag_and_invalidates_cached_view() {
        let dir = Directory::new();
        let done = Arc::new(Notify::new());
        let jobs = dir.jobs(done.clone());
        let initial = snapshot(jobs.read(&HeaderMap::new()).await).await;
        let running = snapshot(jobs.apply(submit(&initial)).await).await;
        let mut headers = HeaderMap::new();
        headers.insert(
            header::IF_NONE_MATCH,
            running["revision"].to_string().parse().unwrap(),
        );
        let same = jobs.read(&headers).await;
        assert_eq!(same.status(), StatusCode::NOT_MODIFIED);
        assert_eq!(same.headers()[header::CACHE_CONTROL], "no-store");
        let mut updates = jobs.board.lock().await.tasks.snapshots.clone();
        done.notify_one();
        timeout(Duration::from_secs(5), updates.changed())
            .await
            .unwrap()
            .unwrap();
        let finished = snapshot(jobs.read(&headers).await).await;
        assert_ne!(finished["revision"], running["revision"]);
        assert_eq!(finished["items"][0]["output"], "complete");
        let invalid = jobs.apply(edit(&finished, Request::Cancel { id: 1 })).await;
        assert_eq!(invalid.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(snapshot(jobs.read(&HeaderMap::new()).await).await, finished);
    }

    #[test]
    fn reject_unknown_or_ambiguous_input_fields() {
        let valid = json!({"revision":nonce(),"request":{"op":"cancel","id":1}});
        assert!(serde_json::from_value::<Change>(valid.clone()).is_ok());
        for key in ["route", "token", "jobs"] {
            let mut bad = valid.clone();
            bad[key] = json!("ignored");
            assert!(serde_json::from_value::<Change>(bad).is_err());
        }
    }
}
