//! One explicitly configured origin for the desktop's private inference service.
//! A partial configuration must not fall through to another provider.
use reqwest::Client;
use std::{env, ffi::OsStr, time::Duration};

const SETTINGS: [&str; 3] = ["RT_REMOTE_BASE_URL", "RT_REMOTE_API_KEY", "RT_REMOTE_MODEL"];

#[derive(Clone)]
pub struct Server {
    pub base: String,
    pub speech: String,
    pub key: String,
    pub model: String,
    pub task_client: Option<Client>,
}

pub fn configured() -> bool {
    SETTINGS.iter().any(|name| env::var_os(name).is_some())
}

fn task_mode(value: Option<&OsStr>) -> Result<bool, String> {
    match value {
        None => Ok(false),
        Some(value) if value == "server" => Ok(true),
        _ => Err("Set RT_REMOTE_TASKS to server or unset it.".into()),
    }
}

impl Server {
    pub fn from_env(api: bool) -> Result<Option<Self>, String> {
        let tasks = task_mode(env::var_os("RT_REMOTE_TASKS").as_deref())?;
        if !configured() {
            if tasks {
                return Err("Server tasks require RT_REMOTE settings.".into());
            }
            return Ok(None);
        }
        if api
            || [
                "RT_CHAT_BASE_URL",
                "RT_CHAT_MODEL",
                "RT_CHAT_API_KEY",
                "RT_PRIME_TEAM_ID",
                "RT_WORKER_BASE_URL",
                "RT_WORKER_MODEL",
                "RT_WORKER_API_KEY",
                "RT_WARM_PLANNER",
                "RT_WHISPER_MODEL",
                "RT_LLAMA_SERVER",
                "RT_GGUF_MODEL",
                "RT_PIPER_PYTHON",
                "RT_PIPER_MODEL",
                "RT_ASR_MODEL",
                "RT_VOICE_MODEL",
            ]
            .iter()
            .any(|name| env::var_os(name).is_some())
        {
            return Err("Use RT_REMOTE settings without --api or other provider settings.".into());
        }
        let [base, key, model] = SETTINGS.map(|name| env::var(name).unwrap_or_default());
        Self::parse(&base, key, model, tasks).map(Some)
    }

    pub(super) fn parse(
        raw: &str,
        key: String,
        model: String,
        tasks: bool,
    ) -> Result<Self, String> {
        let message = "Use an HTTPS inference URL ending in /v1 or a loopback tunnel.";
        let mut url = reqwest::Url::parse(raw).map_err(|_| message)?;
        let scheme = match url.scheme() {
            "https" => "wss",
            "http"
                if url.host_str() == Some("127.0.0.1")
                    && raw.starts_with("http://127.0.0.1:")
                    && url.port().is_some() =>
            {
                "ws"
            }
            _ => return Err(message.into()),
        };
        if raw.len() > 2048
            || raw.contains(['@', '\\', '%'])
            || raw.split('/').any(|p| matches!(p, "." | ".."))
            || raw.bytes().any(|b| !b.is_ascii_graphic())
            || url.port() == Some(0)
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
            || !matches!(url.path(), "/v1" | "/v1/")
        {
            return Err(message.into());
        }
        if !(16..=4096).contains(&key.len()) || !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("Invalid RT_REMOTE_API_KEY.".into());
        }
        if !(1..=128).contains(&model.len())
            || !model
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._/:-".contains(&b))
        {
            return Err("Invalid RT_REMOTE_MODEL.".into());
        }
        url.set_path("/v1");
        let base = url.to_string();
        url.set_scheme(scheme).map_err(|_| message)?;
        url.set_path("/v1/realtime");
        let task_client = if tasks {
            Some(
                Client::builder()
                    .no_proxy()
                    .redirect(reqwest::redirect::Policy::none())
                    .retry(reqwest::retry::never())
                    .tcp_nodelay(true)
                    .connect_timeout(Duration::from_secs(3))
                    .timeout(crate::model::PLANNER_TIMEOUT)
                    .build()
                    .map_err(|_| "Cannot configure server tasks.")?,
            )
        } else {
            None
        };
        Ok(Self {
            base,
            speech: url.to_string(),
            key,
            model,
            task_client,
        })
    }

    // The initial task GET can warm the first foreground request through
    // the same private SSH forward. A busy HTTP/1 socket is never reserved
    // for another request. HTTPS clients retain separate pools.
    pub fn planner_pool(&self) -> Option<Client> {
        self.task_client
            .as_ref()
            .filter(|_| self.base.starts_with("http://127.0.0.1:"))
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(url: &str) -> Result<Server, String> {
        Server::parse(
            url,
            "private-test-key".into(),
            "org/model:version".into(),
            false,
        )
    }

    #[test]
    fn server_tasks_require_explicit_opt_in() {
        assert!(!task_mode(None).unwrap());
        assert!(task_mode(Some(OsStr::new("server"))).unwrap());
        for value in ["", " server", "Server", "local", "true", "server\n"] {
            assert!(task_mode(Some(OsStr::new(value))).is_err());
        }
    }

    #[test]
    fn same_origin_chat_and_speech() {
        let s = parse("https://EXAMPLE.org:8443/v1/").unwrap();
        assert_eq!(s.base, "https://example.org:8443/v1");
        assert_eq!(s.speech, "wss://example.org:8443/v1/realtime");
        let s = parse("http://127.0.0.1:9300/v1").unwrap();
        assert_eq!(s.speech, "ws://127.0.0.1:9300/v1/realtime");
    }

    #[tokio::test]
    async fn only_tunnel_server_tasks_share_the_foreground_pool() {
        for (url, tunnel) in [
            ("http://127.0.0.1:9300/v1", true),
            ("https://127.0.0.1:9300/v1", false),
            ("https://example.org/v1", false),
        ] {
            for enabled in [false, true] {
                let server =
                    Server::parse(url, "private-test-key".into(), "chat".into(), enabled).unwrap();
                assert_eq!(server.task_client.is_some(), enabled);
                assert_eq!(server.planner_pool().is_some(), enabled && tunnel);
            }
        }
    }

    #[test]
    fn refuse_mixed_routes_and_credentials_in_addresses() {
        for bad in [
            "http://edge.test/v1",
            "http://localhost:8000/v1",
            "http://127.0.0.1/v1",
            "http://127.0.0.1:0/v1",
            "https://test/../v1",
            "https://test/%2e/v1",
            "https://test/v1?key=123",
            "https://test/v1#key",
            "https://test:password@evil.test/v1",
            "https://test/v1/realtime",
            "https://test/v1\n",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        for bad in ["", "bad", "untrusted\ncredentials", "untrusted credentials"] {
            assert!(Server::parse("https://test/v1", bad.into(), "chat".into(), false).is_err());
        }
    }
}
