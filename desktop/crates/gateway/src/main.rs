//! Private single-user Linux inference server. Keep the listener on loopback
//! behind SSH or a TLS reverse proxy. Never expose the model's own HTTP port.
mod cooldown;
mod jobs;
mod relay;
mod vision;
mod voice;

use axum::{
    extract::{DefaultBodyLimit, Request, State, WebSocketUpgrade},
    http::{header, StatusCode, Uri},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    serve::ListenerExt,
    Json, Router,
};
use cooldown::Cooldown;
use reqwest::{header::HeaderValue, Client, Url};
use rt_gateway::Asr;
use serde_json::{json, Value};
use std::{env, sync::Arc, time::Duration};
use subtle::ConstantTimeEq;
use tokio::{
    net::TcpListener,
    sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError},
};
use voice::Voice;

type Shared = Arc<Service>;
struct Service {
    auth: String,
    asr: Asr,
    voice: Voice,
    planner: Provider,
    worker: Option<Provider>,
    visual: Option<Provider>,
    profile: Option<ManagedProfile>,
    capacity: Capacity,
    jobs: Option<jobs::Jobs>,
}

// An optional report from the pinned launcher. Never infer weights from
// aliases, or relay arbitrary model metadata from an upstream provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
enum ManagedProfile {
    #[serde(rename = "prime-small-en-v1")]
    Small,
    #[serde(rename = "prime-base-en-v1")]
    Base,
    #[serde(rename = "prime-hosted-small-en-v1")]
    HostedSmall,
    #[serde(rename = "prime-hosted-base-en-v1")]
    HostedBase,
    #[serde(rename = "prime-vision-small-en-v1")]
    VisionSmall,
    #[serde(rename = "prime-vision-base-en-v1")]
    VisionBase,
}

impl ManagedProfile {
    fn parse(
        args: &[std::ffi::OsString],
        cuda_required: bool,
        planner: &Provider,
        worker: Option<&Provider>,
        whisper: &str,
        voice: Option<&std::ffi::OsStr>,
    ) -> Result<Option<Self>, String> {
        use std::path::Path;
        let invalid = "Invalid managed gateway profile.";
        let value = match args {
            [] => return Ok(None),
            [flag, id] if flag == "--managed-profile" => id.to_str().ok_or(invalid)?,
            _ => return Err(invalid.into()),
        };
        let profile: Self = serde_json::from_value(json!(value)).map_err(|_| invalid)?;
        let hosted = matches!(profile, Self::HostedSmall | Self::HostedBase);
        let file = match profile {
            Self::Small | Self::HostedSmall | Self::VisionSmall => "ggml-small.en.bin",
            Self::Base | Self::HostedBase | Self::VisionBase => "ggml-base.en.bin",
        };
        let worker = worker.ok_or(invalid)?;
        let planner_matches = if hosted {
            planner.base == "https://api.pinference.ai/api/v1"
        } else {
            planner.base == "http://127.0.0.1:8087/v1" && planner.model == "qwen"
        };
        if !cuda_required
            || !planner_matches
            || worker.base != "http://127.0.0.1:8088/v1"
            || worker.model != "qwen"
            || !Path::new(whisper).ends_with(file)
            || !Path::new(voice.ok_or(invalid)?).ends_with("en_US-ljspeech-medium.onnx")
        {
            return Err(invalid.into());
        }
        Ok(Some(profile))
    }
}

struct Capacity {
    foreground: Arc<Semaphore>,
    workers: Arc<Semaphore>,
    visual: Arc<Semaphore>,
    waiting: Semaphore,
    max_wait: Duration,
}

impl Capacity {
    fn new(max_wait: Duration) -> Self {
        Self {
            foreground: Arc::new(Semaphore::new(4)),
            workers: Arc::new(Semaphore::new(2)),
            visual: Arc::new(Semaphore::new(1)),
            waiting: Semaphore::new(2),
            max_wait,
        }
    }

    async fn admit(&self, stream: bool) -> Result<OwnedSemaphorePermit, StatusCode> {
        let slots = if stream {
            &self.foreground
        } else {
            &self.workers
        };
        match slots.clone().try_acquire_owned() {
            Ok(permit) => return Ok(permit),
            Err(TryAcquireError::Closed) => return Err(StatusCode::SERVICE_UNAVAILABLE),
            Err(TryAcquireError::NoPermits) if stream => return Err(StatusCode::TOO_MANY_REQUESTS),
            Err(TryAcquireError::NoPermits) => {}
        }
        // Desktop-owned tasks release their slot between draft and review.
        // Let a review wait briefly behind server jobs without replaying
        // either pass. Only waiting requests hold this extra permit.
        let _place = self
            .waiting
            .try_acquire()
            .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
        tokio::time::timeout(self.max_wait, self.workers.clone().acquire_owned())
            .await
            .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?
            .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)
    }
}

#[derive(Clone)]
struct Provider {
    base: String,
    key: Option<String>,
    team: Option<HeaderValue>,
    model: String,
    client: Client,
    cooldown: Cooldown,
}

fn base_url(raw: &str) -> Result<String, String> {
    let url = Url::parse(raw).map_err(|_| "Invalid chat upstream URL.")?;
    let local = matches!(url.host_str(), Some("127.0.0.1" | "[::1]"));
    if !(url.scheme() == "https" || url.scheme() == "http" && local)
        || url.query().is_some()
        || url.fragment().is_some()
        || url.password().is_some()
        || !url.username().is_empty()
        || url.port() == Some(0)
    {
        return Err("Use a loopback or HTTPS upstream without embedded credentials.".into());
    }
    Ok(url.as_str().trim_end_matches('/').to_owned())
}

impl Provider {
    async fn optional_ready(provider: Option<&Self>) -> bool {
        match provider {
            Some(backend) => backend.ready().await,
            None => true,
        }
    }

    fn load(prefix: &str, fallback: Option<&str>) -> Result<Self, String> {
        let raw = env::var(format!("{prefix}_BASE_URL")).map_err(|_| "Missing model base URL.")?;
        let key = env::var_os(format!("{prefix}_API_KEY"))
            .map(|v| v.into_string().map_err(|_| "Invalid provider key."))
            .transpose()?;
        let team = if prefix == "RT_CHAT" {
            env::var_os("RT_PRIME_TEAM_ID")
                .map(|v| v.into_string().map_err(|_| "Invalid RT_PRIME_TEAM_ID."))
                .transpose()?
        } else {
            None
        };
        let model = env::var(format!("{prefix}_MODEL"))
            .ok()
            .or_else(|| fallback.map(String::from))
            .ok_or("Missing chat model.")?;
        if !(1..=128).contains(&model.len())
            || !model
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._/:-".contains(&b))
        {
            return Err("Invalid chat model alias.".into());
        }
        Self::new(&raw, key, model, team.as_deref())
    }

    fn new(
        raw: &str,
        key: Option<String>,
        model: String,
        team: Option<&str>,
    ) -> Result<Self, String> {
        let team = rt_tasks::provider::prime_header(Some(raw), key.as_deref(), team)?;
        let base = base_url(raw)?;
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .tcp_nodelay(true)
            .connect_timeout(Duration::from_secs(4))
            .build()
            .map_err(|_| "Failed to initialize planner client.")?;
        Ok(Self {
            base,
            model,
            key,
            team,
            client,
            cooldown: Cooldown::default(),
        })
    }

    fn authenticated(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let request = match &self.team {
            Some(team) => request.header("x-prime-team-id", team.clone()),
            None => request,
        };
        match &self.key {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }

    async fn ready(&self) -> bool {
        let request = self
            .client
            .get(format!("{}/models", self.base))
            .timeout(Duration::from_secs(4));
        let Ok(mut response) = self.authenticated(request).send().await else {
            return false;
        };
        if !response.status().is_success() {
            return false;
        }
        let mut buf = Vec::new();
        loop {
            match response.chunk().await {
                Ok(Some(chunk)) if buf.len() + chunk.len() <= 2 * 1024 * 1024 => {
                    buf.extend_from_slice(&chunk)
                }
                Ok(None) => break,
                _ => return false,
            }
        }
        serde_json::from_slice::<Value>(&buf)
            .ok()
            .is_some_and(|data| {
                data["data"]
                    .as_array()
                    .is_some_and(|models| models.iter().any(|m| m["id"] == self.model))
            })
    }
}

async fn authorize(State(service): State<Shared>, req: Request, next: Next) -> Response {
    // This is a machine client. Never accept browser-originated WebSockets.
    let headers = req.headers();
    let mut values = headers.get_all(header::AUTHORIZATION).iter();
    let valid = values
        .next()
        .is_some_and(|value| bool::from(value.as_bytes().ct_eq(service.auth.as_bytes())));
    if !valid || values.next().is_some() || headers.contains_key(header::ORIGIN) {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    next.run(req).await
}

async fn health(State(service): State<Shared>) -> Response {
    let (planner, worker, visual) = tokio::join!(
        service.planner.ready(),
        Provider::optional_ready(service.worker.as_ref()),
        Provider::optional_ready(service.visual.as_ref()),
    );
    if !planner || !worker || !visual {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    Json(health_report(
        &service.planner.model,
        service.profile,
        service.jobs.as_ref().map(jobs::Jobs::available),
    ))
    .into_response()
}

fn health_report(model: &str, profile: Option<ManagedProfile>, tasks: Option<bool>) -> Value {
    let mut response = json!({"status":"ready", "model":model});
    if let Some(profile) = profile {
        response["profile"] = json!(profile);
    }
    if let Some(available) = tasks {
        response["server_tasks"] = json!(available);
    }
    response
}

async fn realtime(State(service): State<Shared>, uri: Uri, ws: WebSocketUpgrade) -> Response {
    match uri.query() {
        Some("intent=transcription") => ws
            .max_message_size(32768)
            .max_frame_size(32768)
            .on_upgrade(move |socket| async move { service.asr.serve(socket).await }),
        Some("model=voice") => ws
            .max_message_size(98368)
            .max_frame_size(98368)
            .on_upgrade(move |socket| async move { service.voice.serve(socket).await }),
        _ => StatusCode::BAD_REQUEST.into_response(),
    }
}

// Only forward the desktop planner's fixed request envelope. Credentials,
// headers and upstream selection are local to this service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Chat,
    Worker,
    Vision,
}

fn lab_sampling(key: &str, body: &Value, planner: &Provider) -> bool {
    if !cfg!(feature = "voice-lab")
        || planner.base != "http://127.0.0.1:8001/v1"
        || planner.model != "Qwen3.5-35B-A3B"
        || body["stream"] != true
    {
        return false;
    }
    let Some(value) = body[key].as_f64() else {
        return false;
    };
    match key {
        "temperature" => (0.0..=2.0).contains(&value),
        "top_p" => (0.05..=1.0).contains(&value),
        "top_k" => matches!(body[key].as_u64(), Some(0..=100)),
        "repeat_penalty" => (0.5..=2.0).contains(&value),
        _ => false,
    }
}

fn validate(body: &Value, planner: &Provider, private_vision: bool) -> Option<Route> {
    let stream = body["stream"].as_bool()?;
    let messages = body["messages"].as_array()?;
    // Bind the reviewed destination to this request. Older gateways reject
    // the extra field, even with the same token, URL and public model name.
    let bound = match body.get("rt_private_vision") {
        None => false,
        Some(Value::Bool(true)) if private_vision => true,
        _ => return None,
    };
    if body["model"] != planner.model
        || !(1..=128).contains(&messages.len())
        || !(1..=1024).contains(&body["max_completion_tokens"].as_u64()?)
        || body.as_object()?.keys().any(|k| {
            !matches!(
                k.as_str(),
                "model" | "messages" | "stream" | "max_completion_tokens" | "rt_private_vision"
            ) && !(stream && k == "tools" && body[k].is_array())
                && !lab_sampling(k, body, planner)
        })
    {
        return None;
    }
    if messages.iter().all(vision::text_message) {
        return (!bound).then_some(if stream { Route::Chat } else { Route::Worker });
    }
    if !stream || body.get("tools").is_some() || !vision::visual_question(messages) {
        return None;
    }
    // Only an explicit, validated local role can receive private frames.
    // An unavailable or busy vision backend must never fall back to chat.
    if private_vision {
        return bound.then_some(Route::Vision);
    }
    // A legacy hosted image request shares the HTTPS planner's capacity.
    let key = planner.key.as_deref()?;
    (planner.base.starts_with("https://")
        && !key.is_empty()
        && key.bytes().all(|b| b.is_ascii_graphic()))
    .then_some(Route::Chat)
}

async fn chat(
    State(service): State<Shared>,
    Json(body): Json<Value>,
) -> Result<Response, StatusCode> {
    dispatch_chat(
        &service.planner,
        service.worker.as_ref(),
        service.visual.as_ref(),
        &service.capacity,
        body,
    )
    .await
}

async fn dispatch_chat(
    planner: &Provider,
    worker: Option<&Provider>,
    visual: Option<&Provider>,
    capacity: &Capacity,
    body: Value,
) -> Result<Response, StatusCode> {
    let route = validate(&body, planner, visual.is_some()).ok_or(StatusCode::BAD_REQUEST)?;
    let backend = match route {
        Route::Chat => planner,
        Route::Worker => worker.unwrap_or(planner),
        Route::Vision => visual.ok_or(StatusCode::SERVICE_UNAVAILABLE)?,
    };
    forward(backend, capacity, route, body).await
}

async fn forward(
    backend: &Provider,
    capacity: &Capacity,
    route: Route,
    mut body: Value,
) -> Result<Response, StatusCode> {
    if let Some(rejection) = backend.cooldown.rejection() {
        return Ok(rejection);
    }
    // Local capacity rejections carry no upstream rate-limit information.
    let stream = route != Route::Worker;
    let permit = if route == Route::Vision {
        capacity
            .visual
            .clone()
            .try_acquire_owned()
            .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?
    } else {
        capacity.admit(stream).await?
    };
    if let Some(fields) = body.as_object_mut() {
        fields.remove("rt_private_vision");
    }
    body["model"] = json!(backend.model);
    let timeout = Duration::from_secs(if stream { 25 } else { 90 });
    let request = backend
        .client
        .post(format!("{}/chat/completions", backend.base))
        .timeout(timeout)
        .json(&body);
    // A concurrent 429 may arrive during worker admission or serialization.
    if let Some(rejection) = backend.cooldown.rejection() {
        return Ok(rejection);
    }
    // Header wait and body forwarding share one absolute budget.
    let deadline = tokio::time::Instant::now() + timeout;
    let upstream = backend
        .authenticated(request)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    if upstream.status() == StatusCode::TOO_MANY_REQUESTS {
        return Ok(backend.cooldown.limited(upstream.headers()));
    }
    if !upstream.status().is_success() {
        return Err(StatusCode::BAD_GATEWAY);
    }
    let mime = if stream {
        "text/event-stream"
    } else {
        "application/json"
    };
    Ok((
        [
            (header::CONTENT_TYPE, mime),
            (header::CACHE_CONTROL, "no-store"),
        ],
        relay::body(upstream, permit, deadline),
    )
        .into_response())
}

#[tokio::main]
async fn main() -> Result<(), String> {
    // A CPU development build can share the same binary path. Refuse it
    // before loading any model or binding a production listener.
    let cuda = env::var_os("RT_REQUIRE_CUDA");
    if let Some(required) = &cuda {
        if required != "1" {
            return Err("Use RT_REQUIRE_CUDA=1 or leave it unset.".into());
        }
        if !cfg!(feature = "cuda") {
            return Err("RT_REQUIRE_CUDA requires a CUDA gateway build.".into());
        }
    }
    let token = env::var("RT_GATEWAY_TOKEN").map_err(|_| "Missing RT_GATEWAY_TOKEN.")?;
    if !(16..=4096).contains(&token.len()) || !token.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("Invalid gateway token.".into());
    }
    let port = env::var("RT_GATEWAY_PORT")
        .unwrap_or_else(|_| "9041".into())
        .parse::<u16>()
        .map_err(|_| "Invalid port.")?;
    let planner = Provider::load("RT_CHAT", None)?;
    let worker = if env::var_os("RT_WORKER_BASE_URL").is_some() {
        Some(Provider::load("RT_WORKER", Some(&planner.model))?)
    } else if env::var_os("RT_WORKER_API_KEY").is_some() || env::var_os("RT_WORKER_MODEL").is_some()
    {
        return Err("Specify RT_WORKER_BASE_URL or unset worker overrides.".into());
    } else {
        None
    };
    let path = env::var("RT_WHISPER_MODEL").map_err(|_| "Missing RT_WHISPER_MODEL.")?;
    let profile = ManagedProfile::parse(
        &env::args_os().skip(1).collect::<Vec<_>>(),
        cuda.is_some(),
        &planner,
        worker.as_ref(),
        &path,
        env::var_os("RT_PIPER_MODEL").as_deref(),
    )?;
    let visual = vision::configured(profile, &planner, worker.as_ref(), &token)?;
    let asr = tokio::task::spawn_blocking(move || Asr::load(&path));
    let voice = Voice::load().await?;
    let asr = asr.await.map_err(|_| "ASR startup failed.")??;
    let listener = TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|_| "Unable to bind gateway on loopback.")?;
    let capacity = Capacity::new(Duration::from_secs(5));
    // Do not recover a queued job until every component and the listener
    // are ready. A cold worker may still be loading weights at service boot.
    let jobs = if let Some(path) = env::var_os("RT_GATEWAY_STATE_DIR") {
        let backend = worker
            .as_ref()
            .ok_or("Server tasks require a separate RT_WORKER_BASE_URL.")?;
        if backend.base == planner.base {
            return Err("Use a separate worker endpoint for server tasks.".into());
        }
        tokio::time::timeout(Duration::from_secs(90), async {
            while !backend.ready().await {
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        })
        .await
        .map_err(|_| "Worker unavailable. Server tasks were not resumed.")?;
        Some(jobs::start(
            path.into(),
            backend.clone(),
            capacity.workers.clone(),
        )?)
    } else {
        None
    };
    let service = Arc::new(Service {
        auth: format!("Bearer {token}"),
        planner,
        worker,
        visual,
        profile,
        asr,
        voice,
        capacity,
        jobs,
    });
    let routes = Router::new()
        .route("/v1/health", get(health))
        .route(
            "/v1/tasks",
            get(jobs::list)
                .post(jobs::change)
                .layer(DefaultBodyLimit::max(16 * 1024)),
        )
        .route("/v1/realtime", get(realtime))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(512 * 1024))
        .layer(middleware::from_fn_with_state(service.clone(), authorize))
        .with_state(service);
    println!(
        "Listening on {}",
        listener.local_addr().map_err(|_| "Invalid listener.")?
    );
    // Small transcript and audio frames should not wait on a delayed ACK.
    let listener = listener.tap_io(|socket| {
        if let Err(error) = socket.set_nodelay(true) {
            eprintln!("Could not set TCP_NODELAY: {error}");
        }
    });
    axum::serve(listener, routes)
        .await
        .map_err(|_| "Inference service failed.".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;
    use std::task::Poll;

    #[test]
    fn managed_health_preserves_public_alias_and_never_reports_private_routes() {
        let model = |url, name: &str| {
            Provider::new(url, Some("private-key".into()), name.into(), None).unwrap()
        };
        let local = model("http://127.0.0.1:8087/v1", "qwen");
        let hosted = model("https://api.pinference.ai/api/v1", "provider/foreground");
        let worker = model("http://127.0.0.1:8088/v1", "qwen");
        let voice = Some(OsStr::new("/private/en_US-ljspeech-medium.onnx"));
        for (id, planner, variant) in [
            ("prime-small-en-v1", &local, "small"),
            ("prime-base-en-v1", &local, "base"),
            ("prime-vision-small-en-v1", &local, "small"),
            ("prime-vision-base-en-v1", &local, "base"),
            ("prime-hosted-small-en-v1", &hosted, "small"),
            ("prime-hosted-base-en-v1", &hosted, "base"),
        ] {
            let args = ["--managed-profile".into(), id.into()];
            let path = format!("/private/ggml-{variant}.en.bin");
            let profile =
                ManagedProfile::parse(&args, true, planner, Some(&worker), &path, voice).unwrap();
            assert_eq!(
                health_report(&planner.model, profile, Some(true)),
                json!({"status":"ready","model":planner.model,"profile":id,"server_tasks":true})
            );
        }

        // Even exact aliases and filenames aren't evidence on a custom launch.
        let path = "/private/ggml-small.en.bin";
        let parse = ManagedProfile::parse;
        let ordinary = parse(&[], true, &local, Some(&worker), path, voice).unwrap();
        assert_eq!(
            health_report(&local.model, ordinary, None),
            json!({"status":"ready","model":"qwen"})
        );
        let args = ["--managed-profile".into(), "prime-small-en-v1".into()];
        let custom = model("http://127.0.0.1:8088/v1", "private-worker");
        for invalid in [
            parse(&args, false, &local, Some(&worker), path, voice),
            parse(&args, true, &hosted, Some(&worker), path, voice),
            parse(&args, true, &local, None, path, voice),
            parse(&args, true, &local, Some(&custom), path, voice),
            parse(&args, true, &local, Some(&local), path, voice),
            parse(
                &args,
                true,
                &local,
                Some(&worker),
                "ggml-base.en.bin",
                voice,
            ),
            parse(&args, true, &local, Some(&worker), path, None),
            parse(&args[..1], true, &local, Some(&worker), path, voice),
            parse(
                &[args[0].clone(), "private-value".into()],
                true,
                &local,
                Some(&worker),
                path,
                voice,
            ),
        ] {
            assert_eq!(invalid.unwrap_err(), "Invalid managed gateway profile.");
        }
    }

    #[tokio::test]
    async fn cooldown_rejects_revisions_and_final_before_admission_but_not_workers() {
        use axum::body::to_bytes;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let calls = Arc::new(AtomicUsize::new(0));
        let chat_calls = calls.clone();
        let upstream = Router::new()
            .route(
                "/chat/completions",
                post(move || {
                    let calls = chat_calls.clone();
                    async move {
                        calls.fetch_add(1, Ordering::Relaxed);
                        (
                            StatusCode::TOO_MANY_REQUESTS,
                            [("retry-after", "0020"), ("x-private", "sensitive")],
                            "provider diagnostics",
                        )
                    }
                }),
            )
            .route("/worker/chat/completions", post(|| async { "ok" }));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, upstream).await.unwrap() });
        let planner = Provider::new(&base, None, "chat".into(), None).unwrap();
        let worker = Provider::new(&format!("{base}/worker"), None, "job".into(), None).unwrap();
        let pool = Capacity::new(Duration::from_secs(5));
        let body = json!({"stream":true, "messages":[{"role":"user","content":"question"}]});
        let first = forward(&planner, &pool, Route::Chat, body.clone())
            .await
            .unwrap();
        assert_eq!(first.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(first.headers()[header::RETRY_AFTER], "20");
        assert_eq!(first.headers()[header::CACHE_CONTROL], "no-store");
        assert!(!first.headers().contains_key("x-private"));
        assert!(to_bytes(first.into_body(), 1).await.unwrap().is_empty());

        for busy in [false, true] {
            let _slots = busy.then(|| pool.foreground.try_acquire_many(4).unwrap());
            let request = forward(&planner, &pool, Route::Chat, body.clone());
            let Poll::Ready(Ok(reply)) = futures_util::poll!(Box::pin(request)) else {
                panic!("rate-limited foreground request should finish immediately");
            };
            assert_eq!(reply.status(), StatusCode::TOO_MANY_REQUESTS);
            let delay = reply.headers()[header::RETRY_AFTER].to_str().unwrap();
            assert!((1..=20).contains(&delay.parse::<u64>().unwrap()));
        }
        let mut background = body;
        background["stream"] = json!(false);
        let reply = forward(&worker, &pool, Route::Worker, background)
            .await
            .unwrap();
        assert_eq!(reply.status(), StatusCode::OK);
        assert_eq!(to_bytes(reply.into_body(), 16).await.unwrap(), "ok");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        server.abort();
    }

    #[test]
    fn prime_team_is_scoped_to_the_configured_planner_for_models_and_chat() {
        let prime = "https://api.pinference.ai/api/v1";
        let provider =
            |url, team| Provider::new(url, Some("fixture-key".into()), "fixture".into(), team);
        let planner = provider(prime, Some("Team_A-42")).unwrap();
        let worker = provider(prime, None).unwrap();
        for path in ["models", "chat/completions"] {
            let request = |p: &Provider| {
                p.authenticated(p.client.get(format!("{}/{path}", p.base)))
                    .build()
                    .unwrap()
            };
            let req = request(&planner);
            let header = &req.headers()["x-prime-team-id"];
            assert_eq!(header, "Team_A-42");
            assert!(header.is_sensitive());
            assert_eq!(req.headers()["authorization"], "Bearer fixture-key");
            assert!(!request(&worker).headers().contains_key("x-prime-team-id"));
        }
        for bad in [
            "https://api.pinference.ai:443/api/v1",
            "https://api.pinference.ai/api/../api/v1",
            "https://api.pinference.ai.example.test/api/v1",
            "http://127.0.0.1:8087/v1",
        ] {
            assert!(provider(bad, Some("Team_A-42")).is_err());
        }
        assert!(provider(prime, Some("bad team")).is_err());
        assert!(Provider::new(prime, None, "fixture".into(), Some("Team_A-42")).is_err());
    }

    #[tokio::test]
    async fn desktop_review_can_wait_behind_server_jobs_without_blocking_chat() {
        let pool = Capacity::new(Duration::from_secs(5));
        let draft = pool.admit(false).await.unwrap();
        let first = pool.workers.acquire().await.unwrap();
        let mut second = Box::pin(pool.workers.acquire());
        assert!(futures_util::poll!(&mut second).is_pending());
        drop(draft);
        let _second = second.await.unwrap();

        let mut review = Box::pin(pool.admit(false));
        assert!(futures_util::poll!(&mut review).is_pending());
        assert!(matches!(
            futures_util::poll!(Box::pin(pool.admit(true))),
            Poll::Ready(Ok(_))
        ));
        drop(first);
        let _review = review.await.unwrap();
        assert_eq!(pool.workers.available_permits(), 0);
        assert_eq!(pool.waiting.available_permits(), 2);
    }

    #[tokio::test]
    async fn full_wait_list_and_full_chat_pool_reject_immediately() {
        let pool = Capacity::new(Duration::from_secs(5));
        let workers = pool.workers.acquire_many(2).await.unwrap();
        let _chat = pool.foreground.acquire_many(4).await.unwrap();
        assert!(matches!(
            futures_util::poll!(Box::pin(pool.admit(true))),
            Poll::Ready(Err(StatusCode::TOO_MANY_REQUESTS))
        ));
        let mut one = Box::pin(pool.admit(false));
        let mut two = Box::pin(pool.admit(false));
        assert!(futures_util::poll!(&mut one).is_pending());
        assert!(futures_util::poll!(&mut two).is_pending());
        assert!(matches!(
            futures_util::poll!(Box::pin(pool.admit(false))),
            Poll::Ready(Err(StatusCode::TOO_MANY_REQUESTS))
        ));
        drop(one);
        drop(two);
        assert_eq!(pool.waiting.available_permits(), 2);
        drop(workers);
        assert_eq!(pool.workers.available_permits(), 2);
    }

    #[tokio::test]
    async fn worker_admission_timeout_releases_waiter_without_reserving_a_worker() {
        let pool = Capacity::new(Duration::from_millis(5));
        let workers = pool.workers.acquire_many(2).await.unwrap();
        assert!(matches!(
            pool.admit(false).await,
            Err(StatusCode::TOO_MANY_REQUESTS)
        ));
        assert_eq!(pool.waiting.available_permits(), 2);
        drop(workers);
        assert_eq!(pool.workers.available_permits(), 2);
    }
}
