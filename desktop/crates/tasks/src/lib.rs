//! A process-owned queue. No filesystem access or background inference runs
//! on the realtime session loop. Workers receive the objective alone.

pub mod provider;

use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    hash::{DefaultHasher, Hash, Hasher},
    io::{self, Write},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::{
    sync::{mpsc, oneshot, watch, Notify},
    task::JoinSet,
};

const PARALLEL: usize = 2;
const MAX_WAITING: usize = 8;
const MAX_SAVED: usize = 24;
const MAX_REQUEST: usize = 2048;
// The browser returns IDs through JSON numbers. Beyond this bound a cancellation
// can round to a different ID.
const MAX_ID: u64 = (1 << 53) - 1;
pub const MAX_OUTPUT: usize = 8192;
type Outcome = Result<(), String>;
type Command = (Request, oneshot::Sender<Outcome>);

#[derive(Deserialize, Serialize, Debug)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    Submit { objective: String },
    Retry { id: u64 },
    Forget { id: u64 },
    Cancel { id: u64 },
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "snake_case")]
enum Status {
    Queued,
    Running,
    Interrupted,
    Failed,
    Cancelled,
    Done,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Item {
    id: u64,
    objective: String,
    status: Status,
    output: String,
    updated_ms: u64,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub fn validate_items(items: &[Item]) -> Result<(), String> {
    State {
        last: MAX_ID,
        items: items.to_owned(),
        ..State::default()
    }
    .validate()
}

impl Item {
    pub fn active(&self) -> bool {
        matches!(self.status, Status::Queued | Status::Running)
    }

    fn update(&mut self, status: Status, output: String) {
        self.status = status;
        self.output = output;
        self.updated_ms = now();
    }
}

#[derive(Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    destination: String,
    last: u64,
    items: Vec<Item>,
}
impl State {
    fn bind_remote(&mut self) {
        // A forwarded port and alias can point to a different private server
        // on every launch. Never infer consent from them or store a token
        // fingerprint. A distinct marker also prevents automatic recovery
        // when switching to a custom planner at the very same address.
        self.destination = "remote-explicit-retry-v1".into();
        for item in &mut self.items {
            if item.status == Status::Queued {
                item.update(
                    Status::Interrupted,
                    "Remote session restarted. Check the server before choosing Retry.".into(),
                );
            }
        }
    }

    // Route equality is a recovery guard, not authentication. Avoid persisting
    // provider URLs (including private path segments), model names or keys.
    // Hash changes across Rust releases conservatively require explicit retry.
    fn bind_route(&mut self, endpoint: &str, model: &str) {
        let mut hash = DefaultHasher::new();
        (endpoint, model).hash(&mut hash);
        let route = format!("route-v2-{:016x}", hash.finish());
        if self.destination != route {
            for item in &mut self.items {
                if matches!(item.status, Status::Queued | Status::Interrupted) {
                    item.update(Status::Interrupted,
                        "Worker settings changed. Retry to share this objective with the current provider.".into());
                }
            }
            self.destination = route;
        }
    }

    fn validate(&self) -> Outcome {
        let mut ids = std::collections::HashSet::new();
        if self.last > MAX_ID
            || self.items.len() > MAX_SAVED
            || self
                .items
                .iter()
                .filter(|i| i.status == Status::Running)
                .count()
                > PARALLEL
            || self
                .items
                .iter()
                .filter(|i| i.status == Status::Queued)
                .count()
                > MAX_WAITING
            || self.items.iter().any(|i| {
                i.id == 0
                    || !ids.insert(i.id)
                    || i.id > self.last
                    || i.objective.trim().is_empty()
                    || i.objective.len() > MAX_REQUEST
                    || i.output.len() > MAX_OUTPUT
                    || matches!(i.status, Status::Running | Status::Queued) && !i.output.is_empty()
            })
        {
            return Err("Inconsistent task store. Original preserved.".into());
        }
        Ok(())
    }

    fn apply(&mut self, request: Request) -> Outcome {
        use Request::*;
        let queued = self
            .items
            .iter()
            .filter(|i| i.status == Status::Queued)
            .count();
        if matches!(request, Submit { .. } | Retry { .. }) && queued >= MAX_WAITING {
            return Err("The background queue is full.".into());
        }
        if let Submit { objective } = request {
            let objective = objective.trim();
            if objective.is_empty() || objective.len() > MAX_REQUEST {
                return Err("Enter a background task of 1 to 2048 bytes.".into());
            }
            if self.items.len() >= MAX_SAVED {
                return Err("Forget an old task to make room.".into());
            }
            self.last = self
                .last
                .checked_add(1)
                .filter(|&n| n <= MAX_ID)
                .ok_or("Exhausted task IDs.")?;
            self.items.push(Item {
                id: self.last,
                objective: objective.into(),
                status: Status::Queued,
                output: String::new(),
                updated_ms: now(),
            });
            return Ok(());
        }
        let id = match request {
            Retry { id } | Forget { id } | Cancel { id } => id,
            Submit { .. } => unreachable!(),
        };
        let index = self
            .items
            .iter()
            .position(|i| i.id == id)
            .ok_or("Unknown task.")?;
        let item = &mut self.items[index];
        let active = matches!(item.status, Status::Running | Status::Queued);
        match request {
            Cancel { .. } if active => item.update(Status::Cancelled, String::new()),
            Forget { .. } if !active => {
                self.items.remove(index);
            }
            Retry { .. } if !active && item.status != Status::Done => {
                let mut item = self.items.remove(index);
                item.update(Status::Queued, String::new());
                self.items.push(item);
            }
            _ => return Err("That operation is unavailable for this task.".into()),
        }
        Ok(())
    }
}

#[cfg(unix)]
fn private_owner(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: get the process effective uid without reading any environment variables.
    meta.uid() == unsafe { geteuid() } && meta.mode() & 0o077 == 0
}

// Reject links, pipes and shared files before opening them. In particular,
// opening a preexisting FIFO for the writer lock could hang startup.
fn check_file(path: &std::path::Path) -> io::Result<Option<u64>> {
    let meta = match path.symlink_metadata() {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if !meta.is_file() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if !private_owner(&meta) || meta.nlink() != 1 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
    }
    Ok(Some(meta.len()))
}

struct Store {
    path: PathBuf,
    _lock: File,
}

fn private_file(path: PathBuf, exclusive: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).create_new(exclusive);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

impl Store {
    fn open(path: PathBuf) -> Result<(Self, State), String> {
        if !path.is_absolute() {
            return Err("Use an absolute RT_STATE_DIR.".into());
        }
        let mut options = fs::DirBuilder::new();
        options.recursive(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            options.mode(0o700);
        }
        options
            .create(&path)
            .map_err(|_| "Cannot create task directory.")?;
        let metadata = path
            .symlink_metadata()
            .map_err(|_| "Cannot inspect task directory.")?;
        if !metadata.is_dir() {
            return Err("Expected a private task directory.".into());
        }
        #[cfg(unix)]
        if !private_owner(&metadata) {
            return Err(
                "RT_STATE_DIR must be private and owned by the current user (mode 0700).".into(),
            );
        }
        let lock_path = path.join("tasks.lock");
        let absent = check_file(&lock_path)
            .map_err(|_| "Unsafe task lock. Original preserved.")?
            .is_none();
        let lock = private_file(lock_path, absent).map_err(|_| "Cannot lock task store.")?;
        lock.try_lock()
            .map_err(|_| "Another process owns the task store.")?;
        let store = Self { path, _lock: lock };
        let file = store.path.join("tasks.json");
        let mut state: State = match check_file(&file) {
            Ok(Some(bytes)) if bytes < 2_000_000 => {
                serde_json::from_reader(File::open(file).map_err(|_| "Cannot read tasks.")?)
                    .map_err(|_| "Invalid task store. Original preserved.")?
            }
            Ok(None) => State::default(),
            _ => return Err("Unreadable or oversized task store.".into()),
        };
        state.validate()?;
        for item in &mut state.items {
            if item.status == Status::Running {
                item.update(
                    Status::Interrupted,
                    "Interrupted during shutdown. Retry to run again.".into(),
                );
            }
        }
        Ok((store, state))
    }

    fn save(&self, state: &State) -> io::Result<()> {
        let temp = self.path.join("tasks.tmp");
        if check_file(&temp)?.is_some() {
            fs::remove_file(&temp)?;
        }
        let mut out = private_file(temp.clone(), true)?;
        out.write_all(&serde_json::to_vec(state)?)?;
        out.sync_all()?;
        fs::rename(temp, self.path.join("tasks.json"))?;
        File::open(&self.path)?.sync_all()
    }
}

// One entry per accepted, unprocessed Cancel (including duplicates). Bounded by
// the command channel. Only admission and dispatch share this lock, never I/O.
#[derive(Default)]
struct PendingCancels {
    ids: Mutex<Vec<u64>>,
    changed: Notify,
}

// Only the active join entry owns the strong reference. A retry of the same
// logical ID gets a fresh token and cannot reauthorize an older worker.
pub struct Attempt {
    id: u64,
    cancels: Arc<PendingCancels>,
    live: std::sync::Weak<()>,
    revoked: Arc<AtomicBool>,
}

impl Attempt {
    pub fn cancelled(&self) -> bool {
        let pending = self.cancels.ids.lock().unwrap();
        self.revoked.load(Ordering::Acquire)
            || pending.contains(&self.id)
            || self.live.strong_count() == 0
    }

    /// Drop a slot wait or in-flight provider request as soon as Cancel is
    /// admitted, even while the queue writer is blocked persisting another
    /// result. Only the writer can acknowledge a durable cancellation.
    pub async fn while_active<T>(
        &self,
        operation: impl std::future::Future<Output = Result<T, String>>,
    ) -> Result<T, String> {
        let cancelled = async {
            loop {
                // notify_waiters covers notifications after creation of this
                // future, including the gap between checking and awaiting.
                let changed = self.cancels.changed.notified();
                if self.cancelled() {
                    return;
                }
                changed.await;
            }
        };
        tokio::select! {
            biased;
            _ = cancelled => Err("Background task cancelled.".into()),
            result = operation => result,
        }
    }
}

pub struct Tasks {
    commands: mpsc::Sender<Command>,
    cancels: Arc<PendingCancels>,
    pub snapshots: watch::Receiver<Vec<Item>>,
}

struct Inbox {
    commands: mpsc::Receiver<Command>,
    cancels: Arc<PendingCancels>,
    updates: watch::Sender<Vec<Item>>,
    revoked: Arc<AtomicBool>,
}

impl Tasks {
    /// Passing no route requires explicit retry of queued tasks on restart.
    pub fn open_with<F>(
        path: PathBuf,
        route: Option<(&str, &str)>,
        work: impl Fn(String, Attempt) -> F + Send + 'static,
    ) -> Result<Self, String>
    where
        F: std::future::Future<Output = Result<String, String>> + Send + 'static,
    {
        let (tasks, runner) = Self::prepare(path, route, Arc::default(), work)?;
        tokio::spawn(runner);
        Ok(tasks)
    }

    /// For a process-owned queue, run this future under the owner's lifetime.
    /// Set the terminal latch before dropping the future or its provider.
    pub fn prepare<F>(
        path: PathBuf,
        route: Option<(&str, &str)>,
        revoked: Arc<AtomicBool>,
        work: impl Fn(String, Attempt) -> F + Send + 'static,
    ) -> Result<(Self, impl std::future::Future<Output = ()> + Send + 'static), String>
    where
        F: std::future::Future<Output = Result<String, String>> + Send + 'static,
    {
        let (store, mut state) = Store::open(path)?;
        if let Some((endpoint, model)) = route {
            state.bind_route(endpoint, model);
        } else {
            state.bind_remote();
        }
        store
            .save(&state)
            .map_err(|_| "Cannot persist task recovery.")?;
        let (tasks, inbox) = Self::channel(&state, revoked);
        let runner = run(state, inbox, move |snapshot| store.save(snapshot), work);
        Ok((tasks, runner))
    }

    fn channel(state: &State, revoked: Arc<AtomicBool>) -> (Self, Inbox) {
        let (commands, rx) = mpsc::channel(16);
        let (updates, snapshots) = watch::channel(state.items.clone());
        let cancels = Arc::new(PendingCancels::default());
        let inbox = Inbox {
            commands: rx,
            cancels: cancels.clone(),
            updates,
            revoked,
        };
        (
            Self {
                commands,
                cancels,
                snapshots,
            },
            inbox,
        )
    }

    pub fn request(&self, request: Request) -> Result<oneshot::Receiver<Outcome>, String> {
        let (tx, rx) = oneshot::channel();
        let slot = self
            .commands
            .try_reserve()
            .map_err(|_| "Task service is busy or unavailable.")?;
        if let Request::Cancel { id } = request {
            let mut pending = self.cancels.ids.lock().unwrap();
            pending.push(id);
            slot.send((request, tx));
            drop(pending);
            self.cancels.changed.notify_waiters();
        } else {
            slot.send((request, tx));
        }
        Ok(rx)
    }
}

async fn run<F>(
    mut state: State,
    mut inbox: Inbox,
    save: impl Fn(&State) -> io::Result<()> + Send + Sync + 'static,
    work: impl Fn(String, Attempt) -> F + Send + 'static,
) where
    F: std::future::Future<Output = Result<String, String>> + Send + 'static,
{
    let mut jobs = JoinSet::new();
    let mut active = HashMap::new();
    let store = Arc::new(save);
    let mut ack: Option<oneshot::Sender<Outcome>> = None;
    loop {
        // A worker may finish or be aborted during process teardown. Leave
        // its durable Running marker for recovery, even if its join won.
        if inbox.revoked.load(Ordering::Acquire) {
            return;
        }
        // Commit Running before issuing any billable call. A crash cannot
        // silently repeat one. The same transaction records cancellation.
        let mut start = vec![];
        let running = state
            .items
            .iter()
            .filter(|i| i.status == Status::Running)
            .count();
        for item in state
            .items
            .iter_mut()
            .filter(|i| i.status == Status::Queued)
            .take(PARALLEL.saturating_sub(running))
        {
            item.update(Status::Running, String::new());
            start.push((item.id, item.objective.clone()));
        }
        let disk = store.clone();
        let snapshot = state.clone();
        if !matches!(
            tokio::task::spawn_blocking(move || disk(&snapshot)).await,
            Ok(Ok(()))
        ) {
            // Make a permanent writer failure visible before any rejection.
            // Directory sync can fail after rename, leaving the commit uncertain.
            drop(inbox.updates);
            if let Some(tx) = ack {
                let _ = tx.send(Err("Task store write failed. Workers halted.".into()));
            }
            return;
        }
        inbox.updates.send_replace(state.items.clone());
        if let Some(tx) = ack.take() {
            let _ = tx.send(Ok(()));
        }
        for (id, objective) in start {
            // A cancel may already be behind the command that freed this slot,
            // or it may have arrived during fsync. Leave the committed Running
            // record for that command to cancel in FIFO order, without billing.
            let pending = inbox.cancels.ids.lock().unwrap();
            if inbox.revoked.load(Ordering::Acquire) {
                return;
            }
            if pending.contains(&id) {
                continue;
            }
            let live = Arc::new(());
            let attempt = Attempt {
                id,
                cancels: inbox.cancels.clone(),
                live: Arc::downgrade(&live),
                revoked: inbox.revoked.clone(),
            };
            let handle = jobs.spawn(work(objective, attempt));
            active.insert(handle.id(), (id, handle, live));
        }
        loop {
            tokio::select! {
                // Drain ready joins first even under a continuous command flood.
                // The work queue is bounded and only commands can replenish it.
                biased;
                Some(result) = jobs.join_next_with_id(), if !jobs.is_empty() => {
                    let (job,output) = match result {
                        Ok(pair) => pair,
                        Err(e) => (e.id(),Err("Background worker stopped unexpectedly.".into())),
                    };
                    // Join IDs, unlike logical IDs, cannot match a later retry.
                    let Some((id,_,_))=active.remove(&job) else {continue};
                    if inbox.cancels.ids.lock().unwrap().contains(&id) {
                        continue;
                    }
                    if let Some(item) = state.items.iter_mut().find(|i| i.id==id) {
                        match output {
                            Ok(answer) => item.update(Status::Done,answer),
                            Err(error) => item.update(Status::Failed,error),
                        }
                    }
                }
                command = inbox.commands.recv() => {
                    let Some((request, tx)) = command else { return };
                    if let Request::Cancel { id } = request {
                        let mut pending = inbox.cancels.ids.lock().unwrap();
                        let index = pending.iter().position(|&n| n == id).unwrap();
                        // Retire this attempt before withdrawing the pending
                        // marker. A worker can never observe a gap between them.
                        active.retain(|_, (task, handle, _)| {
                            if *task == id { handle.abort(); false } else { true }
                        });
                        pending.swap_remove(index);
                    }
                    if let Err(e) = state.apply(request) {
                        let _ = tx.send(Err(e));
                        continue;
                    }
                    ack = Some(tx);
                }
            }
            break;
        }
    }
}

use serde_json::{json, Value};
use std::time::Duration;

/// Two tool-free passes with no session, desktop or foreground history.
pub async fn work(
    client: &reqwest::Client,
    base: &str,
    key: Option<&str>,
    model: &str,
    objective: String,
    attempt: &Attempt,
) -> Result<String, String> {
    work_at(
        client,
        &format!("{base}/chat/completions"),
        key,
        model,
        objective,
        attempt,
        || async { Ok(()) },
    )
    .await
}

/// The managed planner must check child readiness before each request.
pub async fn work_at<F>(
    client: &reqwest::Client,
    endpoint: &str,
    key: Option<&str>,
    model: &str,
    objective: String,
    attempt: &Attempt,
    ready: impl Fn() -> F,
) -> Result<String, String>
where
    F: std::future::Future<Output = Result<(), String>>,
{
    let mut messages = vec![
        json!({"role":"system","content":"Answer the user's background request directly. Follow the requested format, length and word count exactly. Give only the requested result, without introductions or extra advice. Be honest about uncertainty. You cannot browse, access the desktop or take external actions."}),
        json!({"role":"user","content":objective}),
    ];
    let draft = attempt
        .while_active(complete(
            client, endpoint, key, model, &messages, attempt, &ready,
        ))
        .await?;
    messages.push(json!({"role":"assistant","content":draft}));
    messages.push(json!({"role":"user","content":"Check that your answer is correct and matches my original request, including its word count and format. Fix any errors. Return only the final answer, without commentary or extra explanation. Keep it under 300 words."}));
    attempt
        .while_active(complete(
            client, endpoint, key, model, &messages, attempt, &ready,
        ))
        .await
}

async fn complete<F>(
    client: &reqwest::Client,
    endpoint: &str,
    key: Option<&str>,
    model: &str,
    messages: &[Value],
    attempt: &Attempt,
    ready: &impl Fn() -> F,
) -> Result<String, String>
where
    F: std::future::Future<Output = Result<(), String>>,
{
    ready().await?;
    let mut req = client.post(endpoint).timeout(Duration::from_secs(90)).json(
        &json!({"model":model,"messages":messages,"stream":false,"max_completion_tokens":1024}),
    );
    if let Some(key) = key {
        req = req.bearer_auth(key);
    }
    // Admission for each HTTP pass, even while the queue is awaiting disk.
    if attempt.cancelled() {
        return Err("Background task cancelled.".into());
    }
    let mut response = req
        .send()
        .await
        .map_err(|_| "Worker connection failed or timed out.")?;
    if !response.status().is_success() {
        return Err(format!("Worker HTTP {}.", response.status()));
    }
    let mut payload = Vec::new();
    while let Some(bytes) = response
        .chunk()
        .await
        .map_err(|_| "Worker response interrupted.")?
    {
        if bytes.len() + payload.len() > 65536 {
            return Err("Worker response too large.".into());
        }
        payload.extend_from_slice(&bytes);
    }
    let data: Value = serde_json::from_slice(&payload).map_err(|_| "Invalid worker response.")?;
    let choice = &data["choices"][0];
    if choice["finish_reason"] != "stop" {
        return Err("Worker did not finish the answer.".into());
    }
    choice["message"]["content"]
        .as_str()
        .map(str::trim)
        .filter(|t| !t.is_empty() && t.len() <= MAX_OUTPUT)
        .map(str::to_owned)
        .ok_or_else(|| "Invalid or oversized worker answer.".into())
}

/// Explicit routing only. Never let a model or quoted instruction enqueue work.
pub fn background(text: &str) -> Option<&str> {
    let text = text.trim();
    let prefix = "work in the background on ";
    text.get(..prefix.len())
        .filter(|s| s.eq_ignore_ascii_case(prefix))
        .map(|_| text[prefix.len()..].trim())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};
    use serde_json::{json, Value};
    use tokio::time::{timeout, Duration};

    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            Self(std::env::temp_dir().join(format!("rt-tasks-{:x}", rand::random::<u64>())))
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn submit(s: &str) -> Request {
        Request::Submit {
            objective: s.to_string(),
        }
    }

    #[test]
    fn recovery_never_replays_a_running_request_or_reuses_a_forgotten_id() {
        let dir = Directory::new();
        let (store, mut state) = Store::open(dir.0.clone()).unwrap();
        assert!(Store::open(dir.0.clone()).is_err());
        state.apply(submit("one")).unwrap();
        state.apply(submit("two")).unwrap();
        state.items[0].status = Status::Running;
        store.save(&state).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(dir.0.join("tasks.json"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }
        drop(store);
        let (_store, mut state) = Store::open(dir.0.clone()).unwrap();
        assert_eq!(state.items[0].status, Status::Interrupted);
        assert_eq!(state.items[1].status, Status::Queued);
        assert!(state.apply(Request::Forget { id: 2 }).is_err());
        state.apply(Request::Forget { id: 1 }).unwrap();
        state.apply(submit("three")).unwrap();
        assert_eq!(state.last, 3);
    }
    #[test]
    fn model_and_route_changes_hold_old_work() {
        let mut state = State::default();
        let base = "http://127.0.0.1/private-path";
        state.bind_route(base, "first");
        state.apply(submit("queued")).unwrap();
        state.bind_route(base, "first");
        assert_eq!(state.items[0].status, Status::Queued);
        state.bind_route(base, "different");
        assert_eq!(state.items[0].status, Status::Interrupted);
        state.apply(Request::Retry { id: 1 }).unwrap();
        state.bind_route("http://127.0.0.1/new", "different");
        assert_eq!(state.items[0].status, Status::Interrupted);
        let stored = serde_json::to_string(&state).unwrap();
        assert!(!stored.contains("127.0.0.1") && !stored.contains("different"));
    }

    #[test]
    fn same_url_and_alias_never_bridge_private_and_custom_routes() {
        let address = "http://127.0.0.1:19041/v1/chat/completions";
        let mut state = State::default();
        // Also covers upgrading an older private-server store, which
        // recorded the same fingerprint as the custom planner.
        state.bind_route(address, "local");
        state.apply(submit("queued")).unwrap();
        state.bind_remote();
        assert_eq!(state.items[0].status, Status::Interrupted);
        state.apply(Request::Retry { id: 1 }).unwrap();
        state.bind_route(address, "local");
        assert_eq!(state.items[0].status, Status::Interrupted);
    }

    #[tokio::test]
    async fn remote_restart_holds_queued_work_until_explicit_retry() {
        timeout(Duration::from_secs(5), async {
            let dir = Directory::new();
            let (store, mut state) = Store::open(dir.0.clone()).unwrap();
            state.bind_remote();
            for name in ["queued", "running", "finished", "cancelled", "failed"] {
                state.apply(submit(name)).unwrap();
            }
            state.items[1].status = Status::Running;
            state.items[2].update(Status::Done, "saved answer".into());
            state.items[3].status = Status::Cancelled;
            state.items[4].update(Status::Failed, "saved error".into());
            let preserved = serde_json::to_value(&state.items[2..]).unwrap();
            store.save(&state).unwrap();
            drop(store);

            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let base = format!("http://{addr}/v1");
            let key = "replacement-server-token";
            let model = "private-alias";
            let (calls, mut received) = mpsc::unbounded_channel();
            let provider = Router::new().route(
                "/v1/chat/completions",
                post(move |body: Json<Value>| {
                    calls
                        .send(body.0["messages"][1]["content"].clone())
                        .unwrap();
                    endpoint(body)
                }),
            );
            let server =
                tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
            let mut tasks = Tasks::open_with(dir.0.clone(), None, move |objective, attempt| {
                let url = base.clone();
                async move {
                    work(
                        &reqwest::Client::new(),
                        &url,
                        Some(key),
                        model,
                        objective,
                        &attempt,
                    )
                    .await
                }
            })
            .unwrap();
            {
                let items = tasks.snapshots.borrow();
                assert_eq!(items[0].status, Status::Interrupted);
                assert_eq!(items[1].status, Status::Interrupted);
                assert_eq!(serde_json::to_value(&items[2..]).unwrap(), preserved);
            }
            let saved = fs::read_to_string(dir.0.join("tasks.json")).unwrap();
            assert!(!saved.contains(key));
            assert!(!saved.contains(model));
            assert!(!saved.contains("127.0.0.1"));
            let recovered: State = serde_json::from_str(&saved).unwrap();
            assert_eq!(recovered.items[0].status, Status::Interrupted);

            request(&tasks, Request::Retry { id: 1 }).await;
            let done = tasks
                .snapshots
                .wait_for(|items| items.iter().any(|i| i.id == 1 && i.status == Status::Done))
                .await
                .unwrap();
            assert_eq!(done.last().unwrap().output, "checked");
            // Exactly the two passes of the explicitly retried objective.
            assert_eq!(received.try_recv().unwrap(), "queued");
            assert_eq!(received.try_recv().unwrap(), "queued");
            assert!(received.try_recv().is_err());
            server.abort();
        })
        .await
        .unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn reject_unsafe_files_and_preserve_malformed_records() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let dir = Directory::new();
        let (store, state) = Store::open(dir.0.clone()).unwrap();
        store.save(&state).unwrap();
        drop(store);
        let file = dir.0.join("tasks.json");
        let lock = dir.0.join("tasks.lock");
        fs::remove_file(&lock).unwrap();
        symlink(&file, &lock).unwrap();
        assert!(Store::open(dir.0.clone()).is_err());
        fs::remove_file(&lock).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(Store::open(dir.0.clone()).is_err());
        fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
        fs::write(&file, b"not JSON").unwrap();
        assert!(Store::open(dir.0.clone()).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"not JSON");
    }

    #[test]
    fn unsafe_ids_and_ambiguous_queue_records_do_not_resume() {
        let mut state = State {
            last: MAX_ID,
            ..State::default()
        };
        assert!(state.apply(submit("one")).is_err());
        state.last = 0;
        state.apply(submit("one")).unwrap();
        state.items[0].output = "a result in a queued record".into();
        assert!(state.validate().is_err());
        state.items[0].output.clear();
        state.items[0].id = 0;
        assert!(state.validate().is_err());
    }

    #[test]
    fn direct_commands_only_and_queue_limits() {
        assert_eq!(
            background("Work in the background on a note"),
            Some("a note")
        );
        assert!(background("say work in the background on a note").is_none());
        let mut state = State::default();
        assert!(state.apply(submit(" ")).is_err());
        for _ in 0..MAX_WAITING {
            state.apply(submit("do it")).unwrap();
        }
        assert!(state.apply(submit("extra")).is_err());
        state.apply(Request::Cancel { id: 1 }).unwrap();
        state.apply(Request::Retry { id: 1 }).unwrap();
        assert_eq!(state.items.last().unwrap().id, 1);
    }
    async fn fixture(
        endpoint: &str,
        objective: String,
        attempt: &Attempt,
    ) -> Result<String, String> {
        work_at(
            &reqwest::Client::new(),
            endpoint,
            None,
            "fixture",
            objective,
            attempt,
            || async { Ok(()) },
        )
        .await
    }

    async fn endpoint(Json(body): Json<Value>) -> Json<Value> {
        assert_eq!(body["stream"], false);
        assert!(body.get("tools").is_none());
        let messages = body["messages"].as_array().unwrap();
        assert!(messages.len() == 2 || messages.len() == 4);
        if messages[1]["content"] == "hold" {
            std::future::pending::<()>().await;
        }
        if messages[1]["content"] == "fail" {
            return Json(json!({"error":"redacted"}));
        }
        let answer = if messages.len() == 2 {
            "draft"
        } else {
            assert_eq!(messages[2]["content"], "draft");
            "checked"
        };
        Json(json!({"choices":[{"message":{"content":answer},"finish_reason":"stop"}]}))
    }

    async fn request(tasks: &Tasks, r: Request) {
        timeout(Duration::from_secs(2), tasks.request(r).unwrap())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn accepted_cancels_win_before_dispatch_and_during_persistence() {
        timeout(Duration::from_secs(5), async {
            let dir = Directory::new();
            let (store, mut state) = Store::open(dir.0.clone()).unwrap();
            for objective in ["first", "second", "queued", "saving"] {
                state.apply(submit(objective)).unwrap();
            }
            let (tasks, inbox) = Tasks::channel(&state, Arc::default());
            let (pause, paused) = oneshot::channel();
            let (release, wait) = std::sync::mpsc::channel();
            let gate = Mutex::new(Some((pause, wait)));
            let (dispatch, mut starts) = mpsc::unbounded_channel();
            let runner = tokio::spawn(run(
                state,
                inbox,
                move |snapshot| {
                    let saving = snapshot
                        .items
                        .iter()
                        .any(|i| i.id == 4 && i.status == Status::Running);
                    if saving {
                        if let Some((pause, wait)) = gate.lock().unwrap().take() {
                            pause.send(()).unwrap();
                            wait.recv_timeout(Duration::from_secs(3)).unwrap();
                        }
                    }
                    store.save(snapshot)
                },
                move |objective, _| {
                    // Observe dispatch synchronously, even if abort wins before
                    // a newly spawned worker gets its first poll.
                    dispatch.send(objective).unwrap();
                    std::future::pending()
                },
            ));
            assert_eq!(starts.recv().await.unwrap(), "first");
            assert_eq!(starts.recv().await.unwrap(), "second");
            // Current-thread runtime: both commands arrive before the actor can
            // process the one that frees slot 1 and promotes the queued item.
            let free = tasks.request(Request::Cancel { id: 1 }).unwrap();
            let mut queued = tasks.request(Request::Cancel { id: 3 }).unwrap();
            paused.await.unwrap();
            free.await.unwrap().unwrap();
            assert!(matches!(
                queued.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            assert_ne!(tasks.snapshots.borrow()[2].status, Status::Cancelled);

            // The second cancellation of 4 belongs to its retry. Neither
            // attempt may escape while the transaction for 3 is blocked.
            let saving = tasks.request(Request::Cancel { id: 4 }).unwrap();
            let retry = tasks.request(Request::Retry { id: 4 }).unwrap();
            let again = tasks.request(Request::Cancel { id: 4 }).unwrap();
            let invalid = tasks.request(Request::Cancel { id: 5 }).unwrap();
            let fresh = tasks.request(submit("fresh")).unwrap();
            while tasks.commands.capacity() > 0 {
                drop(tasks.request(Request::Forget { id: 99 }).unwrap());
            }
            assert!(tasks.request(Request::Cancel { id: 5 }).is_err());
            release.send(()).unwrap();
            for ack in [queued, saving, retry, again, fresh] {
                ack.await.unwrap().unwrap();
            }
            assert!(invalid.await.unwrap().is_err());
            // Neither the invalid cancel nor the rejected one can poison a
            // later allocation of that ID.
            assert_eq!(starts.recv().await.unwrap(), "fresh");
            drop(tasks);
            runner.await.unwrap();
            assert!(starts.recv().await.is_none());
            let (_, saved) = Store::open(dir.0.clone()).unwrap();
            for id in [1, 3, 4] {
                let item = saved.items.iter().find(|i| i.id == id).unwrap();
                assert_eq!(item.status, Status::Cancelled);
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn cancel_drops_a_silent_provider_while_another_completion_is_syncing() {
        timeout(Duration::from_secs(5), async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let (requests, mut received) = mpsc::unbounded_channel();
            let provider = Router::new().route(
                "/chat/completions",
                post(move |_: Json<Value>| {
                    let requests = requests.clone();
                    async move {
                        // Keep the HTTP handler alive without sending headers.
                        // Its drop is observable only after client disconnect.
                        let (held, closed) = oneshot::channel();
                        requests.send(closed).unwrap();
                        std::future::pending::<()>().await;
                        let _ = held.send(());
                    }
                }),
            );
            let server =
                tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
            let dir = Directory::new();
            let (store, mut state) = Store::open(dir.0.clone()).unwrap();
            state.apply(submit("held")).unwrap();
            state.apply(submit("other")).unwrap();
            let (tasks, inbox) = Tasks::channel(&state, Arc::default());
            let (pause, paused) = oneshot::channel();
            let (resume, wait) = std::sync::mpsc::channel();
            let gate = Mutex::new(Some((pause, wait)));
            let pool = Arc::new(tokio::sync::Semaphore::new(1));
            let slots = pool.clone();
            let client = reqwest::Client::builder().no_proxy().build().unwrap();
            let runner = tokio::spawn(run(
                state,
                inbox,
                move |snapshot| {
                    if snapshot.items[1].status == Status::Done {
                        if let Some((pause, wait)) = gate.lock().unwrap().take() {
                            pause.send(()).unwrap();
                            wait.recv_timeout(Duration::from_secs(3)).unwrap();
                        }
                    }
                    store.save(snapshot)
                },
                move |objective, attempt| {
                    let slots = slots.clone();
                    let client = client.clone();
                    let base = base.clone();
                    async move {
                        if objective == "other" {
                            return Ok("finished".into());
                        }
                        let _slot = slots.acquire_owned().await.unwrap();
                        work(&client, &base, None, "fixture", objective, &attempt).await
                    }
                },
            ));
            let closed = received.recv().await.unwrap();
            paused.await.unwrap();
            assert_eq!(pool.available_permits(), 0);
            let mut cancel = tasks.request(Request::Cancel { id: 1 }).unwrap();
            // The writer cannot consume this command or abort any join yet.
            // The provider socket and slot must still be released promptly.
            assert!(closed.await.is_err());
            assert_eq!(pool.available_permits(), 1);
            assert!(matches!(
                cancel.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            assert_eq!(tasks.snapshots.borrow()[0].status, Status::Running);
            resume.send(()).unwrap();
            cancel.await.unwrap().unwrap();
            assert_eq!(tasks.snapshots.borrow()[0].status, Status::Cancelled);
            assert_eq!(tasks.snapshots.borrow()[1].status, Status::Done);
            drop(tasks);
            runner.await.unwrap();
            let (_, saved) = Store::open(dir.0.clone()).unwrap();
            assert_eq!(saved.items[0].status, Status::Cancelled);
            assert_eq!(saved.items[1].output, "finished");
            assert!(received.try_recv().is_err());
            server.abort();
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn cancel_during_draft_blocks_review_even_if_actor_is_saving() {
        interrupt_during_draft(false).await;
    }

    #[tokio::test]
    async fn shutdown_during_draft_blocks_review_and_preserves_running() {
        interrupt_during_draft(true).await;
    }

    async fn interrupt_during_draft(shutdown: bool) {
        timeout(Duration::from_secs(5), async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let planner = format!("http://{}/work", listener.local_addr().unwrap());
            let (requests, mut calls) = mpsc::unbounded_channel();
            let provider = Router::new().route(
                "/work",
                post(move |body: Json<Value>| {
                    let requests = requests.clone();
                    async move {
                        let (release, wait) = oneshot::channel();
                        let count = body.0["messages"].as_array().unwrap().len();
                        requests.send((count, release)).unwrap();
                        let _ = wait.await;
                        endpoint(body).await
                    }
                }),
            );
            let server =
                tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });

            let dir = Directory::new();
            let (store, mut state) = Store::open(dir.0.clone()).unwrap();
            state.apply(submit("go")).unwrap();
            state.apply(submit("old")).unwrap();
            state.items[1].update(Status::Done, "old".into());
            let revoked = Arc::new(AtomicBool::new(false));
            let (mut tasks, inbox) = Tasks::channel(&state, revoked.clone());
            let (pause, paused) = oneshot::channel();
            let (resume, wait) = std::sync::mpsc::channel();
            let gate = Mutex::new(Some((pause, wait)));
            let (finish, mut finished) = mpsc::unbounded_channel();
            let runner = tokio::spawn(run(
                state,
                inbox,
                move |snapshot| {
                    if snapshot.items.len() == 1 {
                        if let Some((pause, wait)) = gate.lock().unwrap().take() {
                            pause.send(()).unwrap();
                            wait.recv_timeout(Duration::from_secs(3)).unwrap();
                        }
                    }
                    store.save(snapshot)
                },
                move |objective, attempt| {
                    let planner = planner.clone();
                    let finish = finish.clone();
                    async move {
                        let result = fixture(&planner, objective, &attempt).await;
                        assert!(finish.send((attempt, result.clone())).is_ok());
                        result
                    }
                },
            ));
            let (pass, draft) = calls.recv().await.unwrap();
            assert_eq!(pass, 2);
            let forget = tasks.request(Request::Forget { id: 2 }).unwrap();
            paused.await.unwrap();
            let cancel = if shutdown {
                revoked.store(true, Ordering::Release);
                None
            } else {
                Some(tasks.request(Request::Cancel { id: 1 }).unwrap())
            };
            draft.send(()).unwrap();
            // The actor cannot dequeue Cancel yet. The worker must decline
            // review on its own, with no network request or timer heuristic.
            let old = tokio::select! {
                _ = calls.recv() => panic!("review sent after cancellation"),
                outcome = finished.recv() => {
                    let (attempt, result) = outcome.unwrap();
                    assert_eq!(result.unwrap_err(), "Background task cancelled.");
                    attempt
                }
            };
            resume.send(()).unwrap();
            forget.await.unwrap().unwrap();
            let Some(cancel) = cancel else {
                // Force the actor to observe the worker's late error without
                // relying on the owner to abort it first.
                runner.await.unwrap();
                let raw = fs::read(dir.0.join("tasks.json")).unwrap();
                let saved: State = serde_json::from_slice(&raw).unwrap();
                assert_eq!(saved.items[0].status, Status::Running);
                let (_, recovered) = Store::open(dir.0.clone()).unwrap();
                assert_eq!(recovered.items[0].status, Status::Interrupted);
                server.abort();
                return;
            };
            cancel.await.unwrap().unwrap();
            assert_eq!(tasks.snapshots.borrow()[0].status, Status::Cancelled);
            request(&tasks, Request::Retry { id: 1 }).await;
            for expected in [2, 4] {
                let (pass, release) = calls.recv().await.unwrap();
                assert_eq!(pass, expected);
                assert!(old.cancelled());
                release.send(()).unwrap();
            }
            {
                let done = tasks
                    .snapshots
                    .wait_for(|s| s[0].status == Status::Done)
                    .await
                    .unwrap();
                assert_eq!(done[0].output, "checked");
            }
            drop(tasks);
            runner.await.unwrap();
            server.abort();
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn two_slots_cancel_retry_complete_and_fail_in_isolation() {
        let dir = Directory::new();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let planner = format!("http://{}/work", listener.local_addr().unwrap());
        tokio::spawn(async move {
            axum::serve(listener, Router::new().route("/work", post(endpoint)))
                .await
                .unwrap()
        });
        let mut tasks = Tasks::open_with(
            dir.0.clone(),
            Some((&planner.clone(), "fixture")),
            move |objective, attempt| {
                let url = planner.clone();
                async move { fixture(&url, objective, &attempt).await }
            },
        )
        .unwrap();
        for objective in ["hold", "hold", "go", "fail"] {
            request(&tasks, submit(objective)).await;
        }
        assert_eq!(tasks.snapshots.borrow()[2].status, Status::Queued);
        request(&tasks, Request::Cancel { id: 1 }).await;
        request(&tasks, Request::Retry { id: 1 }).await;
        let items = timeout(
            Duration::from_secs(3),
            tasks
                .snapshots
                .wait_for(|s| s.iter().any(|i| i.status == Status::Failed)),
        )
        .await
        .unwrap()
        .unwrap()
        .clone();
        let done = items.iter().find(|i| i.id == 3).unwrap();
        assert_eq!(done.status, Status::Done);
        assert_eq!(done.output, "checked");
        assert_eq!(
            items.iter().find(|i| i.id == 1).unwrap().status,
            Status::Running
        );
        request(&tasks, Request::Cancel { id: 1 }).await;
        request(&tasks, Request::Cancel { id: 2 }).await;
        request(&tasks, Request::Forget { id: 1 }).await;
        assert_eq!(tasks.snapshots.borrow().len(), 3);
    }
}
