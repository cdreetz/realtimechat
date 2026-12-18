//! Manual test from the same launcher that will run the agent.
//! No authorization prompts, model requests, text insertion or button presses.
fn main() -> Result<(), String> {
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => {
            rt_host::accessibility_preflight()?;
            println!("Desktop and accessibility preflight succeeded.");
        }
        [flag] if flag == "--calculator" => {
            println!("{}", rt_host::calculator_smoke()?);
        }
        _ => return Err("Usage: check_host [--calculator]".into()),
    }
    Ok(())
}
