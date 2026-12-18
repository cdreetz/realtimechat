//! Closed set of capabilities shared by the planner, coordinator and native hosts.
//! Never accept a model-provided path, bundle identifier, command or shortcut.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum App {
    Editor,
    Browser,
    Notes,
    Calculator,
    Files,
    Terminal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    Left,
    Right,
    Maximize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    OpenApp { app: App },
    FocusApp { app: App },
    SnapWindow { app: App, layout: Layout },
    DescribeDesktop,
    InspectUi { app: App },
    ActivateControl { app: App, handle: String },
    TypeText { app: App, text: String },
}
