//! One process, one loopback controller, one serialized desktop.
mod mail_intent;
mod managed;
mod model;
mod parallel;
mod pipeline;
mod piper;
mod realtime;
mod remote;
mod remote_tasks;
mod session;
mod tasks;
#[cfg(test)]
mod transport_tests;
mod vision;
mod weather;
mod weather_intent;

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    http::{header, HeaderMap, HeaderValue, StatusCode, Uri},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    serve::ListenerExt,
    Router,
};
use rand::Rng;
use serde_json::Value;
use std::{
    env,
    future::{Future, IntoFuture},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, Weak,
    },
    time::Duration,
};
use tokio::{
    net::TcpListener,
    sync::{watch, Semaphore},
    time::{timeout, timeout_at, Instant},
};

const STOP_TIMEOUT: Duration = Duration::from_millis(900);

// The process lifetime is terminal. A controller receipt can resume normal
// Stop, but it can never restore authority after the launcher disappears.
struct Lifetime {
    revoked: Arc<AtomicBool>,
    wake: watch::Sender<()>,
    host: Arc<Semaphore>,
    active: Mutex<Vec<Weak<AtomicBool>>>,
}

impl Lifetime {
    fn new() -> Self {
        Self {
            revoked: Arc::default(),
            wake: watch::channel(()).0,
            host: Arc::new(Semaphore::new(1)),
            active: Mutex::default(),
        }
    }

    fn revoked(&self) -> bool {
        self.revoked.load(Ordering::Acquire)
    }

    fn operation_flag(&self) -> Arc<AtomicBool> {
        // Register under the same lock that cancels the active operation.
        // A racing registration either observes revocation or is cancelled.
        let mut active = self.active.lock().unwrap();
        let flag = Arc::new(AtomicBool::new(self.revoked()));
        active.retain(|item| item.strong_count() != 0);
        active.push(Arc::downgrade(&flag));
        flag
    }

    fn cancel_active(&self) {
        for flag in self
            .active
            .lock()
            .unwrap()
            .drain(..)
            .filter_map(|flag| flag.upgrade())
        {
            flag.store(true, Ordering::Release);
        }
    }

    fn revoke(&self) {
        if self.revoked.swap(true, Ordering::AcqRel) {
            return;
        }
        self.host.close();
        self.cancel_active();
        self.wake.send_replace(());
    }

    // Only real process termination may set the host's irreversible latch.
    // In-process test servers revoke their own lifetime independently.
    fn shutdown_process(&self) {
        rt_host::revoke_process();
        self.revoke();
    }

    async fn ended(&self) {
        // Subscribe before checking so an EOF during admission cannot be lost.
        let mut wake = self.wake.subscribe();
        if !self.revoked() {
            let _ = wake.changed().await;
        }
    }

    async fn while_live(&self, work: impl Future<Output = ()>) {
        tokio::select! {
            biased;
            _ = self.ended() => (),
            _ = work => (),
        }
    }

    fn spawn(
        self: &Arc<Self>,
        work: impl Future<Output = ()> + Send + 'static,
    ) -> tokio::task::JoinHandle<()> {
        let lifetime = self.clone();
        tokio::spawn(async move { lifetime.while_live(work).await })
    }
}

// Serialize controller admission, native Stop and disconnect. The mutex is
// never held across I/O or awaits. Each connection owns a separate receipt
// channel, so a replacement panel cannot acknowledge its predecessor's Stop.
#[derive(Default)]
struct Controller {
    receipt: Option<watch::Sender<Option<(u64, Instant)>>>,
    pending: Option<(u64, Instant)>,
}

struct ControllerLease<'a>(&'a Mutex<Controller>);

impl Drop for ControllerLease<'_> {
    fn drop(&mut self) {
        // Wake pending HTTP requests with failure immediately. Preserve the
        // original deadline for admission even if the HTTP client went away.
        self.0.lock().unwrap().receipt = None;
    }
}

impl Controller {
    fn awaiting_receipt(&self) -> bool {
        self.pending
            .is_some_and(|(_, deadline)| deadline > Instant::now())
    }

    fn claim<'a>(
        slot: &'a Mutex<Self>,
        lifetime: &Lifetime,
    ) -> Result<ControllerLease<'a>, &'static str> {
        let mut state = slot.lock().unwrap();
        if lifetime.revoked() {
            return Err("Session closed.");
        }
        if state.receipt.is_some() {
            return Err("Another tab is already controlling the desktop.");
        }
        if state.awaiting_receipt() {
            return Err("Native Stop was not acknowledged. Reconnect in one second.");
        }
        state.pending = None;
        state.receipt = Some(watch::channel(None).0);
        Ok(ControllerLease(slot))
    }

    fn acknowledge(&mut self, id: u64) -> bool {
        let Some((current, deadline)) = self.pending else {
            // An upgrade that overlapped Stop carries its own input barrier
            // even when there was no active controller at the time.
            return true;
        };
        let received = Instant::now();
        if current != id || received >= deadline {
            return false;
        }
        self.pending = None;
        if let Some(receipt) = &self.receipt {
            receipt.send_replace(Some((id, received)));
        }
        true
    }
}

struct Config {
    live: bool,
    forecasts: bool,
    limited: bool,
    remote: bool,
    voice_quiet_gate: bool,
    #[cfg(feature = "local-asr")]
    recognizer: Option<Arc<tokio::sync::Mutex<rt_local_asr::Recognizer>>>,
    key: Option<String>,
    chat: Option<model::Planner>,
    worker_label: Option<String>,
    inference: Option<watch::Receiver<managed::Status>>,
    tasks: Option<tasks::Tasks>,
    stop: watch::Sender<u64>,
    realtime_url: String,
    asr_model: String,
    voice_model: String,
    piper: Option<piper::Piper>,
    token: String,
    authority: String,
    controller: Mutex<Controller>,
    lifetime: Arc<Lifetime>,
}

fn setting(name: &str, fallback: &str) -> String {
    env::var(name)
        .ok()
        .filter(|x| !x.trim().is_empty())
        .unwrap_or_else(|| fallback.into())
}

impl Config {
    fn mac_app(&self) -> bool {
        cfg!(target_os = "macos")
            && env::current_exe().is_ok_and(|p| p.ends_with("Contents/Helpers/realtime-desktop"))
    }

    fn bundled_mac(&self) -> bool {
        self.live && self.mac_app()
    }

    // Presentation hint only. The native capture path independently checks
    // the locked session, OS version and permission again after consent.
    fn screen_review(&self) -> bool {
        self.bundled_mac()
            && env::var_os("RT_MAC_SCREEN_REVIEW").is_some_and(|v| v == "1")
            && self.chat.as_ref().is_some_and(|p| p.accepts_images())
    }

    // Serialize host admission with /stop. Both take controller before
    // lifetime.active. An expired receipt still blocks the old controller.
    fn begin_operation(&self) -> Option<Arc<AtomicBool>> {
        let controller = self.controller.lock().unwrap();
        if controller.pending.is_some() || self.lifetime.revoked() {
            return None;
        }
        Some(self.lifetime.operation_flag())
    }

    fn local_asr(&self) -> bool {
        #[cfg(feature = "local-asr")]
        {
            self.recognizer.is_some()
        }
        #[cfg(not(feature = "local-asr"))]
        {
            false
        }
    }

    fn new(
        authority: String,
        live: bool,
        limited: bool,
        api: bool,
        voice_quiet_gate: bool,
        lifetime: Arc<Lifetime>,
    ) -> Result<(Self, Option<managed::Runtime>), String> {
        if live {
            #[cfg(target_os = "macos")]
            if limited {
                rt_host::available()?;
            } else {
                rt_host::accessibility_preflight()?;
            }
            #[cfg(not(target_os = "macos"))]
            rt_host::available()?;
        }
        let server = remote::Server::from_env(api)?;
        let remote = server.is_some();
        let key = if let Some(server) = &server {
            Some(server.key.clone())
        } else if api {
            Some(
                env::var("OPENAI_API_KEY")
                    .ok()
                    .filter(|key| !key.trim().is_empty())
                    .ok_or("--api requires OPENAI_API_KEY")?,
            )
        } else {
            None
        };
        #[cfg(not(feature = "local-asr"))]
        if env::var_os("RT_WHISPER_MODEL").is_some() {
            return Err("RT_WHISPER_MODEL requires a build with --features local-asr".into());
        }
        let (chat, worker, runtime) = if let Some(server) = &server {
            let plan = model::Planner::remote(server)?;
            (Some(plan.clone()), Some(plan), None)
        } else if managed::configured() {
            let (runtime, foreground, background) = managed::Runtime::start(live)?;
            (Some(foreground), Some(background), Some(runtime))
        } else {
            let chat = model::Planner::from_env(key.as_deref())?;
            let worker = chat.as_ref().map(|m| m.worker()).transpose()?;
            (chat, worker, None)
        };
        let config = Self {
            live,
            // An offline command or local model session must stay offline.
            forecasts: env::var_os("RT_FORECASTS").map_or(key.is_some(), |v| v == "1"),
            limited,
            remote,
            worker_label: worker.as_ref().map(model::Planner::display_label),
            voice_quiet_gate,
            #[cfg(feature = "local-asr")]
            recognizer: env::var_os("RT_WHISPER_MODEL")
                .map(|path| {
                    rt_local_asr::Recognizer::load(path.to_str().ok_or("Non-UTF-8 model path")?)
                        .map(|r| Arc::new(tokio::sync::Mutex::new(r)))
                })
                .transpose()?,
            key,
            // Validate the voice configuration before resuming persisted
            // work. A failed startup must not dispatch an old request.
            piper: piper::Piper::configured()?,
            tasks: if lifetime.revoked() {
                None
            } else if let Some(server) = server.as_ref().filter(|s| s.task_client.is_some()) {
                let queue = remote_tasks::RemoteTasks::start(server)?;
                Some(tasks::Tasks::Server(queue))
            } else {
                worker
                    .map(|planner| tasks::Tasks::start(planner, &lifetime))
                    .transpose()?
            },
            stop: watch::channel(0).0,
            chat,
            inference: runtime.as_ref().map(|r| r.status.clone()),
            authority,
            realtime_url: server
                .map_or_else(|| "wss://api.openai.com/v1/realtime".into(), |s| s.speech),
            asr_model: if remote {
                "asr".into()
            } else {
                setting("RT_ASR_MODEL", "gpt-live-transcribe")
            },
            voice_model: if remote {
                "voice".into()
            } else {
                setting("RT_VOICE_MODEL", "gpt-realtime-2.1-mini")
            },
            token: rand::rng()
                .sample_iter(rand::distr::Alphanumeric)
                .take(40)
                .map(char::from)
                .collect(),
            controller: Mutex::default(),
            lifetime,
        };
        Ok((config, runtime))
    }
}

fn main() -> Result<(), String> {
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--local-model-child")) {
        return managed::child();
    }
    // A running spawn_blocking call cannot be aborted by dropping its async
    // handle. Allow a bounded drain after revocation even if a host API hangs.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|_| "Cannot initialize desktop runtime.")?;
    let result = runtime.block_on(serve());
    runtime.shutdown_timeout(Duration::from_millis(500));
    result
}

async fn serve() -> Result<(), String> {
    let (mut live, mut api, mut launcher) = (false, false, false);
    let mut limited = false;
    let mut warm = false;
    let mut voice_quiet_gate = false;
    for option in env::args().skip(1) {
        match option.as_str() {
            "--check-host" => {
                rt_host::accessibility_preflight()?;
                println!("Desktop session and accessibility preflight passed.");
                return Ok(());
            }
            #[cfg(target_os = "macos")]
            "--check-calculator" => {
                println!("{}", rt_host::calculator_smoke()?);
                return Ok(());
            }
            "--live" => live = true,
            "--launch-only" => limited = true,
            "--warm-planner" => warm = true,
            "--voice-quiet-gate" => voice_quiet_gate = true,
            "--launcher" => launcher = true,
            "--api" => api = true,
            "-h" | "--help" => {
                println!("realtime-desktop [--live] [--api] [--check-host] [--voice-quiet-gate]
--launch-only allows launches, window lists, reviewed screen questions and reviewed Gmail searches without moving or editing windows.
RT_FORECASTS=1 enables public city forecasts via the National Weather Service. API and remote speech sessions enable them by default. Set 0 to disable.
--voice-quiet-gate tests waiting for 100 ms of quiet before the second speculative voice request.
--warm-planner [--live] submits two short requests to RT_CHAT_BASE_URL and exits without accessing the desktop.
Set RT_LLAMA_SERVER and RT_GGUF_MODEL to absolute paths for managed local planning and workers.
--check-host checks accessibility. On macOS, --check-calculator opens and inspects Calculator.\nBy default, preview typed commands. --live allows real OS actions. --api enables OpenAI speech and planning via OPENAI_API_KEY. See desktop/README.md.");
                return Ok(());
            }
            _ => return Err(format!("Unknown option {option}. Try --help.")),
        }
    }
    if limited && (live || warm) {
        return Err("Choose either --launch-only or --live for this session.".into());
    }
    live |= limited;
    if warm {
        if launcher || api || voice_quiet_gate || managed::configured() || remote::configured() {
            return Err("Use --warm-planner separately with RT_CHAT_BASE_URL.".into());
        }
        let planner =
            model::Planner::from_env(None)?.ok_or("Set RT_CHAT_BASE_URL to warm a planner.")?;
        for (label, desktop) in [("Desktop", true), ("Conversation", false)] {
            let start = std::time::Instant::now();
            planner.warm(live, desktop).await?;
            println!(
                "{label} warm-up completed in {} ms.",
                start.elapsed().as_millis()
            );
        }
        return Ok(());
    }
    let lifetime = Arc::new(Lifetime::new());
    #[cfg(target_os = "macos")]
    {
        if live {
            rt_host::interactive_session()?;
        }
        // Establish a baseline before any startup work. The host repeats
        // this check immediately before a native operation as well.
        if rt_host::process_revoked() {
            lifetime.shutdown_process();
            return Ok(());
        }
        let monitor = lifetime.clone();
        lifetime.spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(250)).await;
                if live {
                    if let Err(message) = rt_host::interactive_session() {
                        eprintln!("{message}");
                        monitor.shutdown_process();
                        return;
                    }
                }
                if rt_host::process_revoked() {
                    monitor.shutdown_process();
                    return;
                }
            }
        });
    }
    if launcher {
        let parent = lifetime.clone();
        std::thread::spawn(move || {
            // EOF and pipe read failures have the same meaning. Revoke
            // here, even if the async runtime is busy with model startup.
            let _ = std::io::copy(&mut std::io::stdin().lock(), &mut std::io::sink());
            parent.shutdown_process();
        });
    }
    let signal = lifetime.clone();
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        signal.shutdown_process();
    });
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .map_err(|e| e.to_string())?;
    let (config, runtime) = Config::new(
        listener.local_addr().unwrap().to_string(),
        live,
        limited,
        api,
        voice_quiet_gate,
        lifetime.clone(),
    )?;
    let config = Arc::new(config);
    if setting("RT_WARM_PLANNER", "0") == "1" {
        if let Some(chat) = config.chat.clone() {
            lifetime.spawn(async move {
                if let Err(error) = chat.warm(live, true).await {
                    eprintln!("{error}");
                }
            });
        }
    }
    if launcher {
        use std::io::Write;
        let mut pipe = std::io::stdout().lock();
        if !lifetime.revoked()
            && writeln!(pipe, "http://{}/#token={}", config.authority, config.token)
                .and_then(|_| pipe.flush())
                .is_err()
        {
            lifetime.shutdown_process();
        }
    } else {
        println!("{} · {} · Ctrl+C to exit\nOpen this private session link in your browser\nhttp://{}/#token={}",
        if live { "LIVE desktop control" } else { "Preview only" },
        if runtime.is_some() && api { "Managed GGUF · OpenAI speech enabled" } else if runtime.is_some() { "Managed GGUF" } else if api { "OpenAI enabled" } else if config.chat.is_some() { "Custom planner" } else { "Local commands" },
        config.authority, config.token);
    }
    // Consecutive status, transcript and tool messages are small. Waiting
    // for a delayed ACK here can cost more than a complete window operation.
    let listener = listener.tap_io(|socket| {
        if let Err(error) = socket.set_nodelay(true) {
            eprintln!("Could not set TCP_NODELAY: {error}");
        }
    });
    let shutdown = lifetime.clone();
    let server = axum::serve(listener, router(config))
        .with_graceful_shutdown(async move { shutdown.ended().await })
        .into_future();
    tokio::pin!(server);
    // Upgraded sockets observe the latch directly. A half-open HTTP request
    // must not hold the process or its managed model children indefinitely.
    // Give ready HTTP responses one controller tick to flush. No operation
    // or approval depends on receiving a response during terminal shutdown.
    let result = tokio::select! {
        result = &mut server => result,
        _ = lifetime.ended() => timeout(Duration::from_millis(16), &mut server)
            .await
            .unwrap_or(Ok(())),
    };
    lifetime.shutdown_process();
    if let Some(runtime) = runtime {
        runtime.shutdown().await;
    }
    result.map_err(|e| e.to_string())
}

fn router(config: Arc<Config>) -> Router {
    Router::new()
        .route("/ws", get(upgrade))
        .route("/stop", post(stop))
        .fallback(get(asset))
        .layer(middleware::from_fn_with_state(config.clone(), protect))
        .with_state(config)
}

async fn stop(headers: HeaderMap, State(config): State<Arc<Config>>) -> StatusCode {
    if headers.contains_key(header::ORIGIN)
        || headers
            .get(header::AUTHORIZATION)
            .and_then(|h| h.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            != Some(config.token.as_str())
    {
        return StatusCode::FORBIDDEN;
    }
    let (mut stopped, id, deadline) = {
        let mut controller = config.controller.lock().unwrap();
        // The session may already be handling an approval on another thread.
        // Cancel the registered worker before publishing the input barrier.
        config.lifetime.cancel_active();
        let mut id = 0;
        config.stop.send_modify(|n| {
            *n += 1;
            id = *n;
        });
        let Some(receipt) = &controller.receipt else {
            return if controller.awaiting_receipt() {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::NO_CONTENT
            };
        };
        let stopped = receipt.subscribe();
        let deadline = Instant::now() + STOP_TIMEOUT;
        controller.pending = Some((id, deadline));
        (stopped, id, deadline)
    };
    // If the controller is unresponsive, the native launcher must close the
    // helper and WebView. Never claim success simply for queuing the signal.
    let result = timeout_at(
        deadline,
        stopped.wait_for(|receipt| receipt.is_some_and(|(sequence, _)| sequence >= id)),
    )
    .await;
    match result {
        Ok(Ok(receipt)) if receipt.is_some_and(|(_, at)| at < deadline) => StatusCode::NO_CONTENT,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    }
}

async fn protect(
    State(config): State<Arc<Config>>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    if req
        .headers()
        .get(header::HOST)
        .and_then(|x| x.to_str().ok())
        != Some(&config.authority)
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut res = tokio::select! {
        biased;
        _ = config.lifetime.ended() => return StatusCode::SERVICE_UNAVAILABLE.into_response(),
        response = next.run(req) => response,
    };
    let headers = res.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_str(&format!(
        "default-src 'self'; img-src 'self' data:; connect-src ws://{}; worker-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'",config.authority)).unwrap());
    res
}

async fn asset(uri: Uri) -> Response {
    let (content_type, body) = match uri.path() {
        "/" | "/index.html" => (
            "text/html; charset=utf-8",
            include_str!("../../../ui/index.html"),
        ),
        "/style.css" => ("text/css", include_str!("../../../ui/style.css")),
        "/app.js" => ("text/javascript", include_str!("../../../ui/app.js")),
        "/mic.js" => ("text/javascript", include_str!("../../../ui/mic.js")),
        "/audio.js" => ("text/javascript", include_str!("../../../ui/audio.js")),
        "/favicon.ico" => return StatusCode::NO_CONTENT.into_response(),
        _ => return StatusCode::NOT_FOUND.into_response(),
    };
    ([(header::CONTENT_TYPE, content_type)], body).into_response()
}

async fn upgrade(
    headers: HeaderMap,
    State(config): State<Arc<Config>>,
    ws: WebSocketUpgrade,
) -> Response {
    let origin = format!("http://{}", config.authority);
    if headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) != Some(origin.as_str()) {
        return StatusCode::FORBIDDEN.into_response();
    }
    // Subscribe before the upgrade response. The peer may already have
    // queued auth and commands when the upgrade callback is first polled.
    let mut emergency = config.stop.subscribe();
    if config.controller.lock().unwrap().awaiting_receipt() {
        // Authentication may finish after the admission deadline. Require
        // even that late client to discard input queued during the Stop.
        emergency.mark_changed();
    }
    let lifetime = config.lifetime.clone();
    ws.max_message_size(32 * 1024)
        .max_frame_size(32 * 1024)
        .on_upgrade(move |socket| async move {
            // Covers idle sockets awaiting authentication, delayed upgrade
            // callbacks, and active sessions even with a blocked writer.
            lifetime
                .while_live(authenticate(socket, config, emergency))
                .await;
        })
}

async fn authenticate(mut socket: WebSocket, config: Arc<Config>, emergency: watch::Receiver<u64>) {
    let Ok(Some(Ok(Message::Text(raw)))) = timeout(Duration::from_secs(4), socket.recv()).await
    else {
        return;
    };
    let Ok(auth) = serde_json::from_str::<Value>(&raw) else {
        return;
    };
    if auth["type"] != "auth" || auth["token"].as_str() != Some(&config.token) {
        return;
    }
    let _lease = match Controller::claim(&config.controller, &config.lifetime) {
        Ok(lease) => lease,
        Err(message) => {
            let error = serde_json::json!({"type":"error","message":message});
            let _ = socket.send(Message::Text(error.to_string().into())).await;
            return;
        }
    };
    session::run(socket, config.clone(), emergency).await;
}
