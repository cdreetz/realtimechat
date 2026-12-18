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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChromeMode {
    Open,
    NewWindow,
    Pair,
    /// Activate (or launch) Chrome, then position its verified window.
    OpenAt(Layout),
    /// Require a new Chrome window identity before placing it.
    NewWindowAt(Layout),
    /// Explicit, local instruction to place an existing Chrome window.
    Place(Layout),
    /// Use only the receipt of an earlier, verified Chrome command.
    Follow(Layout),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    #[serde(skip_deserializing)]
    Chrome {
        mode: ChromeMode,
    },
    #[serde(skip_deserializing)]
    Look {
        question: String,
    },
    /// Request a reviewed visual button lookup. Never a coordinate,
    /// an authorization to press, or a planner-provided tool.
    #[serde(skip_deserializing)]
    Point {
        question: String,
    },
    #[serde(skip_deserializing)]
    DesktopFile {
        corner: Corner,
    },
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
    MinimizeWindow {
        target: String,
    },
    #[serde(skip_deserializing)]
    PlaceWindow {
        target: String,
        layout: Layout,
    },
    #[serde(skip_deserializing)]
    InspectWindow {
        target: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        goal: Option<String>,
    },
    #[serde(skip_deserializing)]
    PressControl {
        number: u8,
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
    pub fn local_only(&self) -> bool {
        self.uses_window_session()
            || matches!(
                self,
                Self::Look { .. }
                    | Self::Point { .. }
                    | Self::DesktopFile { .. }
                    | Self::Chrome { .. }
            )
    }

    pub fn uses_window_controls(&self) -> bool {
        matches!(self, Self::InspectWindow { .. } | Self::PressControl { .. })
    }

    pub fn uses_window_session(&self) -> bool {
        self.uses_window_controls()
            || matches!(
                self,
                Self::ListWindows
                    | Self::FocusWindow { .. }
                    | Self::PlaceWindow { .. }
                    | Self::MinimizeWindow { .. }
            )
    }
}
