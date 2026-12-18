//! Select exactly one owner for background work. Never import or mirror a
//! private local queue when a user selects server-side storage.
use crate::{model::Planner, remote_tasks::RemoteTasks};
pub use rt_tasks::{background, Request};
use rt_tasks::{Item, Tasks as LocalTasks};
use serde_json::{json, Value};
use std::path::PathBuf;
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
    pub fn start(planner: Planner) -> Result<Self, String> {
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
        let destination = planner.destination();
        let route = (!crate::remote::configured())
            .then_some((destination.as_str(), planner.model.as_str()));
        let task_planner = planner.clone();
        LocalTasks::open_with(path, route, move |objective, attempt| {
            let client = task_planner.clone();
            async move { client.work(objective, &attempt).await }
        })
        .map(Self::Local)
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
