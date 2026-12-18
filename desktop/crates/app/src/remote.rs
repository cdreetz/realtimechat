//! One explicitly configured origin for the desktop's private inference service.
//! A partial configuration must not fall through to another provider.
use std::env;

const SETTINGS: [&str; 3] = ["RT_REMOTE_BASE_URL", "RT_REMOTE_API_KEY", "RT_REMOTE_MODEL"];

pub struct Server {
    pub base: String,
    pub speech: String,
    pub key: String,
    pub model: String,
}

pub fn configured() -> bool {
    SETTINGS.iter().any(|name| env::var_os(name).is_some())
}

impl Server {
    pub fn from_env(api: bool) -> Result<Option<Self>, String> {
        if !configured() {
            return Ok(None);
        }
        if api
            || [
                "RT_CHAT_BASE_URL",
                "RT_CHAT_MODEL",
                "RT_CHAT_API_KEY",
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
        Self::parse(&base, key, model).map(Some)
    }

    fn parse(raw: &str, key: String, model: String) -> Result<Self, String> {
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
        Ok(Self {
            base,
            speech: url.to_string(),
            key,
            model,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(url: &str) -> Result<Server, String> {
        Server::parse(url, "private-test-key".into(), "org/model:version".into())
    }

    #[test]
    fn same_origin_chat_and_speech() {
        let s = parse("https://EXAMPLE.org:8443/v1/").unwrap();
        assert_eq!(s.base, "https://example.org:8443/v1");
        assert_eq!(s.speech, "wss://example.org:8443/v1/realtime");
        let s = parse("http://127.0.0.1:9300/v1").unwrap();
        assert_eq!(s.speech, "ws://127.0.0.1:9300/v1/realtime");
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
            assert!(Server::parse("https://test/v1", bad.into(), "chat".into()).is_err());
        }
    }
}
