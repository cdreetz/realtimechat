//! Private single-user Linux inference server. Keep the listener on loopback
//! behind SSH or a TLS reverse proxy. Never expose the model's own HTTP port.
mod voice;

use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Request, State, WebSocketUpgrade},
    http::{header, StatusCode, Uri},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    serve::ListenerExt,
    Json, Router,
};
use reqwest::{Client, Url};
use rt_gateway::Asr;
use serde_json::{json, Value};
use std::{env, sync::Arc, time::Duration};
use subtle::ConstantTimeEq;
use tokio::{net::TcpListener, sync::Semaphore};
use voice::Voice;

type Shared = Arc<Service>;
struct Service {
    auth: String,
    asr: Asr,
    voice: Voice,
    planner: Provider,
    worker: Option<Provider>,
    chat_slots: Arc<Semaphore>,
    job_slots: Arc<Semaphore>,
}

struct Provider {
    base: String,
    key: Option<String>,
    model: String,
    client: Client,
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
    fn load(prefix: &str, fallback: Option<&str>) -> Result<Self, String> {
        let base = base_url(
            &env::var(format!("{prefix}_BASE_URL")).map_err(|_| "Missing model base URL.")?,
        )?;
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
        let key = env::var(format!("{prefix}_API_KEY")).ok();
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
            client,
        })
    }

    fn authenticated(&self, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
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
    let (planner, worker) = tokio::join!(service.planner.ready(), async {
        if let Some(backend) = &service.worker {
            backend.ready().await
        } else {
            true
        }
    });
    if !planner || !worker {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    Json(json!({"status":"ready", "model":service.planner.model})).into_response()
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
fn validate(body: &Value, alias: &str) -> Option<bool> {
    let stream = body["stream"].as_bool()?;
    if body["model"] != alias
        || !body["messages"]
            .as_array()
            .is_some_and(|a| !a.is_empty() && a.len() <= 128)
        || !(1..=1024).contains(&body["max_completion_tokens"].as_u64()?)
        || body.as_object()?.keys().any(|k| {
            !matches!(
                k.as_str(),
                "model" | "messages" | "stream" | "max_completion_tokens"
            ) && !(stream && k == "tools" && body[k].is_array())
        })
    {
        return None;
    }
    Some(stream)
}

async fn chat(
    State(service): State<Shared>,
    Json(mut body): Json<Value>,
) -> Result<Response, StatusCode> {
    let stream = validate(&body, &service.planner.model).ok_or(StatusCode::BAD_REQUEST)?;
    let (backend, slots) = if stream {
        (&service.planner, &service.chat_slots)
    } else {
        (
            service.worker.as_ref().unwrap_or(&service.planner),
            &service.job_slots,
        )
    };
    let permit = slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
    body["model"] = json!(backend.model);
    let request = backend
        .client
        .post(format!("{}/chat/completions", backend.base))
        .timeout(Duration::from_secs(if stream { 25 } else { 90 }))
        .json(&body);
    let upstream = backend
        .authenticated(request)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    if !upstream.status().is_success() {
        return Err(if upstream.status() == StatusCode::TOO_MANY_REQUESTS {
            StatusCode::TOO_MANY_REQUESTS
        } else {
            StatusCode::BAD_GATEWAY
        });
    }
    // Body owns the upstream response and its permit. Client disconnect drops
    // both without waiting for the rest of a speculative completion.
    let chunks = futures_util::stream::try_unfold(
        (upstream, permit, 0usize),
        |(mut response, slot, total)| async move {
            let Some(bytes) = response.chunk().await.map_err(std::io::Error::other)? else {
                return Ok::<_, std::io::Error>(None);
            };
            let total = total + bytes.len();
            if total > 4 * 1024 * 1024 {
                return Err(std::io::Error::other("Oversized planner response"));
            }
            Ok(Some((bytes, (response, slot, total))))
        },
    );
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
        Body::from_stream(chunks),
    )
        .into_response())
}

#[tokio::main]
async fn main() -> Result<(), String> {
    // A CPU development build can share the same binary path. Refuse it
    // before loading any model or binding a production listener.
    if let Some(required) = env::var_os("RT_REQUIRE_CUDA") {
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
    let asr = tokio::task::spawn_blocking(move || Asr::load(&path));
    let voice = Voice::load().await?;
    let service = Arc::new(Service {
        auth: format!("Bearer {token}"),
        planner,
        worker,
        asr: asr.await.map_err(|_| "ASR startup failed.")??,
        voice,
        chat_slots: Arc::new(Semaphore::new(4)),
        job_slots: Arc::new(Semaphore::new(2)),
    });
    let routes = Router::new()
        .route("/v1/health", get(health))
        .route("/v1/realtime", get(realtime))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(512 * 1024))
        .layer(middleware::from_fn_with_state(service.clone(), authorize))
        .with_state(service);
    let listener = TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|_| "Unable to bind gateway on loopback.")?;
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
