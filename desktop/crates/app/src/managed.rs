//! Local GGUF inference. Each role owns a private socket, process lifetime,
//! readiness barrier and crash budget. Nothing here can execute a host tool.
use crate::model::Planner;
use serde::Serialize;
use std::{
    env, fs,
    io::Read,
    os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
    time::Duration,
};
use tokio::{
    sync::{watch, Notify},
    task::JoinHandle,
    time::{sleep, timeout, Instant},
};

const STARTUP: Duration = Duration::from_secs(90);
const WINDOW: Duration = Duration::from_secs(60);
const MAX_STARTS: usize = 3;
const ENV: [&str; 2] = ["RT_LLAMA_SERVER", "RT_GGUF_MODEL"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Phase {
    Standby,
    Loading,
    Warming,
    Ready,
    Restarting,
    Failed,
}

#[derive(Clone, Copy)]
pub struct Status {
    foreground: Phase,
    background: Phase,
}

impl Status {
    pub fn event(self) -> serde_json::Value {
        serde_json::json!({"type":"inference","foreground":self.foreground,
                          "background":self.background})
    }
}

#[derive(Clone, Copy)]
enum Role {
    Foreground,
    Background,
}

impl Role {
    fn name(self) -> &'static str {
        match self {
            Self::Foreground => "fg",
            Self::Background => "bg",
        }
    }

    fn update(self, status: &watch::Sender<Status>, phase: Phase) {
        status.send_modify(|s| match self {
            Self::Foreground => s.foreground = phase,
            Self::Background => s.background = phase,
        });
    }
}

#[derive(Clone)]
pub struct Gate {
    role: Role,
    pub destination: String,
    status: watch::Receiver<Status>,
    demand: Option<Arc<Notify>>,
}

impl Gate {
    pub async fn ready(&self) -> Result<(), String> {
        // Both recovered and newly submitted jobs pass through this gate.
        // notify_one retains the first permit even before the supervisor polls.
        if let Some(demand) = &self.demand {
            demand.notify_one();
        }
        let mut status = self.status.clone();
        let wait = async {
            loop {
                if status.has_changed().is_err() {
                    return Err("Local model stopped.".into());
                }
                let current = *status.borrow_and_update();
                match match self.role {
                    Role::Foreground => current.foreground,
                    Role::Background => current.background,
                } {
                    Phase::Ready => return Ok(()),
                    Phase::Failed => {
                        return Err(
                            "Local model unavailable. Check the model and restart the app.".into(),
                        )
                    }
                    _ => {}
                }
                status.changed().await.map_err(|_| "Local model stopped.")?;
            }
        };
        timeout(STARTUP, wait)
            .await
            .map_err(|_| "Local model startup timed out.")?
    }
}

struct Spec {
    role: Role,
    server: PathBuf,
    model: PathBuf,
    dir: PathBuf,
    client: reqwest::Client,
}

fn checked_path(name: &str, executable: bool) -> Result<PathBuf, String> {
    let path = env::var_os(name)
        .map(PathBuf::from)
        .ok_or_else(|| format!("Set {name} for managed inference."))?;
    if !path.is_absolute() {
        return Err(format!("{name} must be an absolute path."));
    }
    let path = fs::canonicalize(path).map_err(|_| format!("Cannot resolve {name}."))?;
    let meta = path
        .metadata()
        .map_err(|_| format!("Cannot inspect {name}."))?;
    if !meta.is_file() || (executable && meta.permissions().mode() & 0o111 == 0) {
        return Err(format!("Invalid file for {name}."));
    }
    Ok(path)
}

pub fn configured() -> bool {
    ENV.iter().any(|name| env::var_os(name).is_some())
}

// Reopening a changed file on a restart would silently reroute saved work.
fn model_identity(server: &Path, model: &Path) -> Result<String, String> {
    let mut identity = String::from("managed-gguf-v1");
    for file in [server, model] {
        let meta = file
            .symlink_metadata()
            .map_err(|_| "Cannot inspect local model settings.")?;
        if !meta.is_file() {
            return Err("Model settings must name regular files.".into());
        }
        identity.push_str(&format!(
            "/{file:?}/{}/{}/{}/{}/{}",
            meta.dev(),
            meta.ino(),
            meta.len(),
            meta.mtime(),
            meta.mtime_nsec()
        ));
    }
    Ok(identity)
}

pub struct Runtime {
    pub status: watch::Receiver<Status>,
    stop: watch::Sender<bool>,
    supervisors: Vec<JoinHandle<()>>,
}

impl Runtime {
    pub fn start(live: bool) -> Result<(Self, Planner, Planner), String> {
        for name in [
            "RT_CHAT_BASE_URL",
            "RT_CHAT_MODEL",
            "RT_CHAT_API_KEY",
            "RT_PRIME_TEAM_ID",
            "RT_WORKER_BASE_URL",
            "RT_WORKER_MODEL",
            "RT_WORKER_API_KEY",
            "RT_WARM_PLANNER",
        ] {
            if env::var_os(name).is_some() {
                return Err(format!("Unset {name} when using managed local models."));
            }
        }
        let server = checked_path(ENV[0], true)?;
        let model = checked_path(ENV[1], false)?;
        // Ephemeral socket paths change every launch. Bind task recovery to
        // the selected files instead, using the store's normal fingerprint.
        let identity = model_identity(&server, &model)?;
        let (updates, status) = watch::channel(Status {
            foreground: Phase::Loading,
            background: Phase::Standby,
        });
        let (stop, _) = watch::channel(false);
        let mut runtime = Self {
            status,
            stop,
            supervisors: vec![],
        };
        let mut spawn = |role: Role| -> Result<Planner, String> {
            let dir = PathBuf::from(format!("/tmp/rt-{:032x}", rand::random::<u128>()));
            let socket = dir.join(format!("{}.sock", role.name()));
            let client = reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .retry(reqwest::retry::never())
                .unix_socket(socket)
                .connect_timeout(Duration::from_secs(2))
                .timeout(Duration::from_secs(25))
                .build()
                .map_err(|_| "Cannot configure local model transport.")?;
            let demand = matches!(role, Role::Background).then(|| Arc::new(Notify::new()));
            let gate = Gate {
                role,
                destination: identity.clone(),
                status: runtime.status.clone(),
                demand: demand.clone(),
            };
            let spec = Spec {
                role,
                server: server.clone(),
                model: model.clone(),
                dir,
                client: client.clone(),
            };
            let planner = Planner::local(client, gate);
            let mut stop = runtime.stop.subscribe();
            let tx = updates.clone();
            let warm = planner.clone();
            runtime.supervisors.push(tokio::spawn(async move {
                // Defer the second weight allocation until the first job.
                // Once launched, keep the same supervisor and restart budget.
                if let Some(demand) = demand {
                    tokio::select! {
                        _ = stop.changed() => return,
                        _ = demand.notified() => {}
                    }
                }
                supervise(spec, live, tx, warm, stop).await;
            }));
            Ok(planner)
        };
        let foreground = spawn(Role::Foreground)?;
        let background = spawn(Role::Background)?;
        Ok((runtime, foreground, background))
    }

    pub async fn shutdown(self) {
        self.stop.send_replace(true);
        for supervisor in self.supervisors {
            let _ = supervisor.await;
        }
    }
}

async fn supervise(
    spec: Spec,
    live: bool,
    updates: watch::Sender<Status>,
    planner: Planner,
    mut stop: watch::Receiver<bool>,
) {
    let mut failures = 0;
    loop {
        if failures == MAX_STARTS {
            spec.role.update(&updates, Phase::Failed);
            eprintln!(
                "Local {} inference stopped after repeated failures.",
                spec.role.name()
            );
            return;
        }
        if failures > 0 {
            tokio::select! {
                _ = sleep(Duration::from_millis(250 * failures as u64)) => {},
                _ = stop.changed() => return,
            }
        }
        if *stop.borrow() {
            return;
        }
        if !model_identity(&spec.server, &spec.model).is_ok_and(|id| id == planner.destination())
            || spec.dir.try_exists().unwrap_or(true)
        {
            spec.role.update(&updates, Phase::Failed);
            eprintln!(
                "Local {} settings or socket changed. Restart required.",
                spec.role.name()
            );
            return;
        }
        spec.role.update(&updates, Phase::Loading);
        let Some((error, stable)) = run_once(&spec, live, &updates, &planner, &mut stop).await
        else {
            return;
        };
        eprintln!("Local {} inference: {error}", spec.role.name());
        // Only a full minute of healthy service clears the budget. A slow,
        // consistently failing load must not reset its own retry count.
        failures = if stable { 0 } else { failures + 1 };
    }
}

async fn healthy(spec: &Spec, deadline: Duration) -> bool {
    spec.client
        .get("http://localhost/health")
        .timeout(deadline)
        .send()
        .await
        .is_ok_and(|r| r.status().is_success())
}

async fn watch_health(spec: &Spec) {
    let mut missed = 0;
    while missed < 3 {
        sleep(Duration::from_secs(5)).await;
        if healthy(spec, Duration::from_secs(2)).await {
            missed = 0;
        } else {
            missed += 1;
        }
    }
}

async fn run_once(
    spec: &Spec,
    live: bool,
    updates: &watch::Sender<Status>,
    planner: &Planner,
    stop: &mut watch::Receiver<bool>,
) -> Option<(&'static str, bool)> {
    // On Linux current_exe() can return a path ending in " (deleted)"
    // after an atomic update. Re-exec the running image itself so monitor
    // restarts keep the same build and cannot switch to its replacement.
    #[cfg(target_os = "linux")]
    let exe = Path::new("/proc/self/exe");
    #[cfg(not(target_os = "linux"))]
    let Ok(exe) = env::current_exe() else {
        return Some(("Cannot locate model monitor.", false));
    };
    // The monitor watches the pipe independently of this runtime. Dropping
    // the pipe (including after SIGKILL) terminates the model.
    let mut child = match tokio::process::Command::new(exe)
        .arg("--local-model-child")
        .arg(&spec.server)
        .arg(&spec.model)
        .arg(&spec.dir)
        .arg(spec.role.name())
        .env_clear()
        .process_group(0)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => child,
        Err(_) => return Some(("Cannot launch model monitor.", false)),
    };
    let group = child.id();
    let pipe = child.stdin.take();
    let startup = async {
        while !healthy(spec, Duration::from_secs(1)).await {
            sleep(Duration::from_millis(80)).await;
        }
        if matches!(spec.role, Role::Foreground) {
            spec.role.update(updates, Phase::Warming);
            planner.warm(live, true).await?;
            planner.warm(live, false).await?;
        }
        Ok::<_, String>(())
    };
    let mut ready = None;
    let reason = tokio::select! {
        _ = stop.changed() => None,
        _ = child.wait() => Some("Monitor exited."),
        result = timeout(STARTUP, startup) => match result {
            Ok(Ok(())) => {
                spec.role.update(updates, Phase::Ready);
                ready = Some(Instant::now());
                tokio::select! {
                    _ = stop.changed() => None,
                    _ = child.wait() => Some("Model process exited."),
                    _ = watch_health(spec) => Some("Health check failed."),
                }
            }
            Ok(Err(_)) => Some("Model warm-up failed."),
            Err(_) => Some("Model startup timed out."),
        },
    };
    let stable = ready.is_some_and(|t| t.elapsed() >= WINDOW);
    spec.role.update(
        updates,
        if reason.is_some() {
            Phase::Restarting
        } else {
            Phase::Failed
        },
    );
    drop(pipe);
    // The monitor normally kills and reaps the server. If the monitor itself
    // was killed or frozen, also clean up its private process group.
    if !matches!(timeout(Duration::from_secs(1), child.wait()).await, Ok(Ok(status)) if status.success())
    {
        if let Some(pid) = group.and_then(|n| i32::try_from(n).ok()).filter(|n| *n > 1) {
            // SAFETY: process_group(0) made this child leader of its own group.
            // A negative pid targets that group and excludes the controller.
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
            let _ = timeout(Duration::from_secs(1), child.wait()).await;
        }
        // Recover a monitor's private home only when the server actually
        // bound our socket. A failed mkdir does not confer ownership.
        let socket = spec.dir.join(format!("{}.sock", spec.role.name()));
        if spec
            .dir
            .symlink_metadata()
            .is_ok_and(|m| m.is_dir() && m.mode() & 0o777 == 0o700)
            && socket
                .symlink_metadata()
                .is_ok_and(|m| m.file_type().is_socket())
        {
            let _ = fs::remove_dir_all(&spec.dir);
        }
    }
    reason.map(|why| (why, stable))
}

// Separate synchronous process. Keep all provider credentials, your home
// directory and the launcher's session token out of the model environment.
pub fn child() -> Result<(), String> {
    let args: Vec<_> = env::args_os().skip(2).collect();
    let [server, model, dir, role] = args.as_slice() else {
        return Err("Invalid local model arguments.".into());
    };
    let dir = Path::new(dir);
    let Some(id) = dir.to_str().and_then(|s| s.strip_prefix("/tmp/rt-")) else {
        return Err("Invalid model socket.".into());
    };
    if id.len() != 32 || !id.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("Invalid model socket.".into());
    }
    let (socket, threads, slots, context) = match role.to_str() {
        Some("fg") => ("fg.sock", "4", "3", "16384"),
        Some("bg") => ("bg.sock", "2", "2", "8192"),
        _ => return Err("Invalid model role.".into()),
    };
    fs::DirBuilder::new()
        .mode(0o700)
        .create(dir)
        .map_err(|_| "Cannot create private directory.")?;
    let socket = dir.join(socket);
    let result = (|| {
        let mut process = Command::new(server)
            .arg("--host")
            .arg(&socket)
            .arg("--model")
            .arg(model)
            .args([
                "--alias",
                "local",
                "--threads",
                threads,
                "--threads-batch",
                threads,
                "--parallel",
                slots,
                "--ctx-size",
                context,
                "--jinja",
                "--reasoning",
                "off",
                "--no-ui",
                "--no-slots",
                "--load-mode",
                "none",
            ])
            .env_clear()
            .env("HOME", dir)
            .env("TMPDIR", dir)
            .env("PATH", "/usr/bin:/bin")
            .env("LANG", "C")
            .current_dir(dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| "Cannot start model.")?;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = std::io::stdin().read(&mut [0u8; 1]);
            let _ = tx.send(());
        });
        loop {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                    if matches!(process.try_wait(), Ok(None)) =>
                {
                    continue
                }
                _ => break,
            }
        }
        let _ = process.kill();
        let _ = process.wait();
        Ok(())
    })();
    // Only reached after we exclusively created this random 0700 home.
    // A runtime can leave caches behind. Never follow their symlinks.
    if fs::remove_dir_all(dir).is_err() {
        return Err("Could not remove private model cache.".into());
    }
    result
}
