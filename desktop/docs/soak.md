# Preview server reliability soak

The soak keeps one Linux release process alive across repeated controller disconnects. It uses a private temporary home, a separate task store, authenticated loopback WebSockets and a local HTTP model fixture. The process starts with `--launcher` in preview. It has no display, audio input, provider credentials or external model dependency.

Run in a disposable Linux build environment with readable `/proc/<pid>/smaps_rollup`, Python 3 and the `websockets` package. From `desktop/`, build the binary and choose a run length. An optional final argument selects a different executable, including an unpacked release.

```sh
cargo build --release --locked -p realtime-desktop
python3 tests/soak.py --turns 200
python3 tests/soak.py --turns 10000 > /tmp/desktop-soak.json
```

## Workload

Each cycle covers ten foreground turns, two authenticated connections and one background task. The first connection submits the task, waits for the draft request to reach the provider and disconnects with an approval pending. The next controller checks the running task and replays the old approval against its first prompt. Only the current decision may take effect.

The fixture sends the first token of two streaming replies, then withholds a valid desktop tool call. The client uses the WebSocket **Stop** command on one turn and the authenticated native HTTP stop endpoint on the other. The fixture attempts to finish both responses after cancellation. A cancelled transport can close before the late bytes arrive. The test rejects unexpected action events, stale reply text and duplicate final replies throughout the cycle.

The client acknowledges the server's native Stop with its unique receipt over the existing WebSocket. With an active controller, the HTTP request needs this acknowledgement to succeed. The separate `tests/interruptions.py` probe also submits a terminal command between notification and acknowledgement to simulate input already queued on the other connection. That command must never dispatch. It records when the client has seen both the playback reset and the HTTP response.

The same controller stops a pending approval, retries its obsolete ID against a new prompt and submits the current approval twice. The test requires exactly one simulated insertion. A separate multi-action command withholds the final transcript until the first action finishes. The remaining actions must execute once in order. The background task either completes draft and review or gets cancelled mid-draft, alternating each cycle. The client checks the outcome and forgets the task. The fixture checks request counts after every cycle.

## Reading the report

Standard output contains a JSON report. Progress goes to standard error. Require a zero exit status because the report is emitted before resource limits and graceful shutdown are verified.

* `--warmup` defaults to 100 extra turns. Warm-up and measurement counts must be positive multiples of ten. The provider totals include warm-up. Latencies exclude it.
* `ms.turn` measures first transcript submission to final reply for completed turns, including the denial and the scripted approval round trips. `preview` and `planner` split those samples. The successful streamed planner response includes a 2 ms fixture delay.
* `ms.cancel` measures a stop request to receipt of `clear_audio`. The native and panel paths are also reported separately. The client requires the session to return to idle. `ms.connect` includes authentication and the initial task snapshot. Each distribution includes count, median, nearest-rank p95 and maximum.
* The first idle sample follows warm-up. Later samples use the same Rust PID after both controllers have disconnected and a 20 ms settling interval. The report records resident memory in KiB, open file descriptors and threads. By default, any sampled idle increase above 32 MiB or four descriptors fails the test. `--rss-budget-mib` and `--fd-budget` set those tolerances. Each cycle also has a 12-second watchdog.

A 10,000-turn measured run expects 6,000 completions, 3,000 stops, 1,000 abandoned approvals and 1,000 worker jobs. The timings measure loopback scheduling, simulated actions and protocol handling. They exclude speech recognition, real desktop actions and Internet latency. Idle samples can detect sustained resource growth but miss transient peaks and small leaks below the thresholds.
