//! Map the optional standalone Piper stream to this session's speech turn.
use crate::session::Event;
use rt_speech::Response;
use tokio::sync::mpsc;

pub struct Piper(rt_speech::Piper);

impl Piper {
    pub fn configured() -> Result<Option<Self>, String> {
        Ok(rt_speech::Piper::configured()?.map(Self))
    }

    pub async fn speak(
        &self,
        generation: u64,
        mut phrases: mpsc::Receiver<String>,
        tx: mpsc::Sender<Event>,
    ) -> Result<(), String> {
        while let Some(phrase) = phrases.recv().await {
            let audio = self.0.request(phrase).await?;
            forward(generation, audio, &tx).await?;
        }
        Ok(())
    }
}

async fn forward(
    generation: u64,
    mut audio: mpsc::Receiver<Response>,
    tx: &mpsc::Sender<Event>,
) -> Result<(), String> {
    while let Some(frame) = audio.recv().await {
        match frame {
            Response::Pcm(chunk) => tx
                .send(Event::Speech { generation, chunk })
                .await
                .map_err(|_| "Cancelled")?,
            Response::End(result) => return result,
        }
    }
    Err("Local speech worker disconnected.".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn packets_keep_generation_and_require_terminal_status() {
        let (input, audio) = mpsc::channel(2);
        input.send(Response::Pcm(vec![2, 0])).await.unwrap();
        input.send(Response::End(Ok(()))).await.unwrap();
        let (tx, mut rx) = mpsc::channel(1);
        forward(17, audio, &tx).await.unwrap();
        let Some(Event::Speech { generation, chunk }) = rx.recv().await else {
            panic!("Expected PCM");
        };
        assert_eq!(generation, 17);
        assert_eq!(chunk, [2, 0]);
        let (input, audio) = mpsc::channel(1);
        drop(input);
        assert!(forward(18, audio, &tx).await.is_err());
    }
}
