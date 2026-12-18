//! Keep ONNX warm across turns. The task holds the child while a phrase is
//! outstanding. Dropping a cancelled read also kills the partially read child,
//! so it cannot leave stale PCM or a blocked writer behind.
use crate::session::Event;
use std::{env, path::PathBuf, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
    sync::{mpsc, Mutex},
    time::timeout,
};

pub struct Piper {
    python: PathBuf,
    model: PathBuf,
    idle: Mutex<Option<Child>>,
}

impl Piper {
    pub fn configured() -> Result<Option<Self>, String> {
        let Some(model) = env::var_os("RT_PIPER_MODEL").map(PathBuf::from) else {
            return Ok(None);
        };
        let python = env::var_os("RT_PIPER_PYTHON")
            .map(PathBuf::from)
            .ok_or("Specify RT_PIPER_PYTHON for the local voice.")?;
        if !python.is_absolute()
            || !python.is_file()
            || !model.is_absolute()
            || !model.is_file()
            || !model.with_added_extension("json").is_file()
        {
            return Err("Expected absolute paths to the Piper Python executable and model with adjacent .json config.".into());
        }
        let mut voice = Self {
            python,
            model,
            idle: Mutex::new(None),
        };
        voice.idle = Mutex::new(Some(voice.spawn()?));
        Ok(Some(voice))
    }

    fn spawn(&self) -> Result<Child, String> {
        Command::new(&self.python)
            .env_clear()
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .args(["-I", "-u", "-c", include_str!("piper.py")])
            .arg(&self.model)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| "Cannot launch local Piper voice.".into())
    }

    pub async fn speak(
        &self,
        generation: u64,
        mut phrases: mpsc::Receiver<String>,
        tx: mpsc::Sender<Event>,
    ) -> Result<(), String> {
        while let Some(phrase) = phrases.recv().await {
            let mut idle = self.idle.lock().await;
            let mut child = match idle.take() {
                Some(child) => child,
                None => self.spawn()?,
            };
            timeout(
                Duration::from_secs(20),
                send_phrase(&mut child, &phrase, generation, &tx),
            )
            .await
            .map_err(|_| "Local synthesis timed out.")??;
            *idle = Some(child);
        }
        Ok(())
    }
}

async fn send_phrase(
    child: &mut Child,
    text: &str,
    generation: u64,
    tx: &mpsc::Sender<Event>,
) -> Result<(), String> {
    const FAILURE: &str =
        "Local speech worker failed. Check the Piper model, Python and installed packages.";
    let input = child.stdin.as_mut().ok_or(FAILURE)?;
    input
        .write_u32_le(text.len() as u32)
        .await
        .map_err(|_| FAILURE)?;
    input
        .write_all(text.as_bytes())
        .await
        .map_err(|_| FAILURE)?;
    let output = child.stdout.as_mut().ok_or(FAILURE)?;
    let mut total = 0;
    loop {
        let mut len = output.read_u32_le().await.map_err(|_| FAILURE)? as usize;
        if len == 0 {
            return if total > 0 {
                Ok(())
            } else {
                Err("No audio from local voice.".into())
            };
        }
        if !len.is_multiple_of(2) || len > 48_000 * 60 - total {
            return Err("Invalid voice stream length.".into());
        }
        total += len;
        while len > 0 {
            let mut chunk = vec![0; len.min(9600)];
            output.read_exact(&mut chunk).await.map_err(|_| FAILURE)?;
            len -= chunk.len();
            tx.send(Event::Speech { generation, chunk })
                .await
                .map_err(|_| "Cancelled")?;
        }
    }
}
