#![cfg(target_os = "linux")]

use rt_host::{available, execute};
use rt_protocol::{Action, App, Layout};
use std::time::Instant;

#[test]
#[ignore = "isolated Xvfb session only, via tests/xvfb.sh"]
fn native_desktop() -> Result<(), String> {
    assert_eq!(std::env::var("RT_HOST_TEST").as_deref(), Ok("1"));
    available()?;
    let timed = |action: Action| {
        let start = Instant::now();
        let result = execute(&action);
        eprintln!("{action:?} took {:?}, {result:?}", start.elapsed());
        result
    };
    let app = App::Editor;
    timed(Action::OpenApp { app })?;
    timed(Action::OpenApp {
        app: App::Calculator,
    })?;
    timed(Action::FocusApp { app })?;
    let description = timed(Action::DescribeDesktop)?;
    assert!(description.contains("Calculator") && description.contains("Foreground Editor"));
    for layout in [Layout::Left, Layout::Right, Layout::Maximize] {
        timed(Action::SnapWindow { app, layout })?;
    }
    assert!(timed(Action::FocusApp { app: App::Terminal }).is_err());
    Ok(())
}
