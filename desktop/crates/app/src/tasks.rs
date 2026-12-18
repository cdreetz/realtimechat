//! Select exactly one owner for background work. Never import or mirror a
//! private local queue when a user selects server-side storage.
use crate::{model::Planner, remote_tasks::RemoteTasks, Lifetime};
pub use rt_tasks::{background, Request};
use rt_tasks::{Item, Tasks as LocalTasks};
use serde_json::{json, Value};
use std::{path::PathBuf, sync::Arc};
use tokio::sync::{oneshot, watch};

pub enum Tasks {
    Local(LocalTasks),
    Server(RemoteTasks),
}
pub enum Snapshots {
    Local(watch::Receiver<Vec<Item>>),
    Server(watch::Receiver<(Vec<Item>, Option<String>)>),
}

impl Snapshots {
    pub async fn changed(&mut self) -> Result<(), watch::error::RecvError> {
        match self {
            Self::Local(rx) => rx.changed().await,
            Self::Server(rx) => rx.changed().await,
        }
    }

    pub fn event(&mut self) -> Value {
        match self {
            Self::Local(rx) => json!({"type":"tasks","items":*rx.borrow_and_update()}),
            Self::Server(rx) => {
                let snapshot = rx.borrow_and_update();
                json!({"type":"tasks","items":snapshot.0,"revision":snapshot.1})
            }
        }
    }
}

impl Tasks {
    pub(super) fn start(planner: Planner, lifetime: &Arc<Lifetime>) -> Result<Self, String> {
        let path = match std::env::var_os("RT_STATE_DIR") {
            Some(path) => PathBuf::from(path),
            None => {
                let home =
                    PathBuf::from(std::env::var_os("HOME").ok_or("Missing HOME or RT_STATE_DIR.")?);
                if cfg!(target_os = "macos") {
                    home.join("Library/Application Support/RealtimeDesktop/Tasks")
                } else {
                    home.join(".local/state/realtime-desktop")
                }
            }
        };
        Self::start_at(path, planner, lifetime)
    }

    fn start_at(path: PathBuf, planner: Planner, lifetime: &Arc<Lifetime>) -> Result<Self, String> {
        let destination = planner.destination();
        let route = (!crate::remote::configured())
            .then_some((destination.as_str(), planner.model.as_str()));
        let task_planner = planner.clone();
        let (tasks, runner) = LocalTasks::prepare(
            path,
            route,
            lifetime.revoked.clone(),
            move |objective, attempt| {
                let client = task_planner.clone();
                async move { client.work(objective, &attempt).await }
            },
        )?;
        lifetime.spawn(runner);
        Ok(Self::Local(tasks))
    }

    pub fn snapshots(&self) -> Snapshots {
        match self {
            Self::Local(tasks) => Snapshots::Local(tasks.snapshots.clone()),
            Self::Server(tasks) => Snapshots::Server(tasks.snapshots.clone()),
        }
    }

    pub fn status(&self) -> Option<watch::Receiver<&'static str>> {
        match self {
            Self::Local(_) => None,
            Self::Server(tasks) => Some(tasks.status.clone()),
        }
    }

    pub fn request(
        &self,
        request: Request,
        revision: Option<String>,
    ) -> Result<oneshot::Receiver<Result<(), String>>, String> {
        match self {
            Self::Local(tasks) if revision.is_none() => tasks.request(request),
            Self::Local(_) => Err("Reopen the local task list and try again.".into()),
            Self::Server(tasks) => tasks.request(request, revision),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{io::AsyncReadExt, net::TcpListener, time::Duration};

    #[tokio::test]
    async fn revocation_closes_local_runner_during_unanswered_request() {
        tokio::time::timeout(Duration::from_secs(5), async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/work", listener.local_addr().unwrap());
            let path = std::env::temp_dir().join(format!("rt-revoke-{:x}", rand::random::<u64>()));
            let lifetime = Arc::new(Lifetime::new());
            let tasks = Tasks::start_at(path.clone(), Planner::fixture(url), &lifetime).unwrap();
            let mut snapshots = tasks.snapshots();
            let submit = Request::Submit {
                objective: "held".into(),
            };
            tasks.request(submit, None).unwrap().await.unwrap().unwrap();
            let (mut provider, _) = listener.accept().await.unwrap();
            let mut first = [0; 4];
            provider.read_exact(&mut first).await.unwrap();
            assert_eq!(&first, b"POST");
            lifetime.cancel_active();
            assert_eq!(snapshots.event()["items"][0]["status"], "running");
            lifetime.revoke();
            // Keep both the provider and queue handle alive. Only the process
            // lifetime can end the runner and close its watch channel here.
            assert!(snapshots.changed().await.is_err());
            let raw = std::fs::read(path.join("tasks.json")).unwrap();
            let state: Value = serde_json::from_slice(&raw).unwrap();
            assert_eq!(state["items"][0]["status"], "running");
            std::fs::remove_dir_all(path).unwrap();
        })
        .await
        .unwrap();
    }
}
