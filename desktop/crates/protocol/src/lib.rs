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
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    OpenApp {
        app: App,
    },
    FocusApp {
        app: App,
    },
    SnapWindow {
        app: App,
        layout: Layout,
    },
    DescribeDesktop,
    // These capabilities name existing windows on this controller's
    // desktop. A planner or task cannot construct them over the wire.
    #[serde(skip_deserializing)]
    ListWindows,
    #[serde(skip_deserializing)]
    FocusWindow {
        target: String,
    },
    #[serde(skip_deserializing)]
    PlaceWindow {
        target: String,
        layout: Layout,
    },
    InspectUi {
        app: App,
    },
    ActivateControl {
        app: App,
        handle: String,
    },
    /// Local grammar only. A model cannot supply its own label to skip
    /// inspection consent. Resolve to a retained target before approval.
    #[serde(skip_deserializing)]
    PressNamedControl {
        app: App,
        label: String,
        role: Option<String>,
    },
    TypeText {
        app: App,
        text: String,
    },
}

impl Action {
    pub fn uses_window_session(&self) -> bool {
        matches!(
            self,
            Self::ListWindows | Self::FocusWindow { .. } | Self::PlaceWindow { .. }
        )
    }
}
