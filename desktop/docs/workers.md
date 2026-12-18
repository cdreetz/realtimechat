# Background work and recovery

Open **Tasks** or say “Work in the background on …”. A worker drafts and reviews an answer in two model requests, without tools, microphone, desktop access or conversation history. **Stop** ends the foreground turn. Use **Cancel** on a task row to stop that attempt. Preview can incur charges.

## Choose where work continues

| Queue owner | What happens when you disconnect |
| --- | --- |
| Desktop helper (default) | Work continues after closing a browser tab. It requires an awake computer and a running helper, even with remote inference. Quitting the Mac app stops the helper. |
| Private Linux gateway (opt-in) | Accepted work continues while the gateway runs, even if the Mac sleeps or the tunnel closes. The helper caches the list in memory. |

Switching owners transfers no tasks. The app leaves the local queue untouched in server mode and keeps no local task file for server work.

### Enable server tasks

1. Run the [private gateway](../crates/gateway/README.md) independently of SSH. The H200 archive’s `bootstrap.sh` defaults `RT_GATEWAY_STATE_DIR` to `$HOME/rt/tasks`. Direct gateway and source launches via `packaging/prime/serve.sh` require this variable to enable server tasks.
2. On Mac, open **Session settings → Remote inference**, enter the [server details](../packaging/macos/README.md#connect-to-a-private-inference-server) and select **Save and run background tasks on this server**. Use **Check server** to verify model and queue support, then **Apply and restart**.
3. Check the storage notice in **Tasks**. **Controller connected** refers to the Mac helper. An unavailable queue disables task changes while other controls remain usable.

With a prepared Prime bundle and the development app in `desktop/dist`, check support and launch preview from `desktop/`.

```sh
python3 packaging/macos/connect.py "$SANDBOX_ID" --server-tasks --check-only
python3 packaging/macos/connect.py "$SANDBOX_ID" --server-tasks
```

For a direct helper launch, use `RT_REMOTE_TASKS=server` alongside `RT_REMOTE_BASE_URL`, `RT_REMOTE_API_KEY` and `RT_REMOTE_MODEL`. Unset `RT_REMOTE_TASKS` to keep the queue on the desktop. Invalid settings fail startup.

When using server tasks through a private loopback tunnel, the planner can reuse the idle HTTP connection from the initial task read. If a task request is in flight, the planner can open another connection without waiting for it. The task deadline remains eight seconds and the planner deadline is 25 seconds. A new shared connection has three seconds to connect. Speech uses separate WebSockets. Direct HTTPS connections retain separate HTTP pools.

### After sleep or a network interruption

While the helper remains open it retries reads automatically. Treat disconnected results as stale. Mac sleep, display sleep and fast user switching end the local session. On return, choose **Restart preview** or relaunch the private connection if SSH dropped. This creates a fresh client. Accepted server jobs continue independently. Jobs owned by the retired helper follow the recovery rules below. If the gateway restarted or changed, verify the destination before reconnecting.

Changes require a current list revision. **If a receipt is missing, check the refreshed list before resubmitting.** The gateway may already have saved the request. The helper never automatically replays writes.

## Recovery after the queue owner exits

| Last saved state | On owner restart with the same store |
| --- | --- |
| Running, including review | Interrupted. Choose **Retry** to start again. |
| Queued on the desktop using Remote inference | Interrupted on every helper restart. Check the tunnel and choose **Retry**. |
| Queued on the gateway, or on the desktop with other providers | Resumes when a slot opens if the worker destination and model match. A changed route or switching into or out of Remote inference requires explicit retry. |
| Done, failed, cancelled or interrupted | Restored without another model request. |
| Forgotten | Absent. Its ID stays retired. |

The owner saves a running marker before dispatch. When the desktop helper shuts down, its local queue stops admitting new model requests. A draft returned after shutdown begins cannot start a review. On restart, an unfinished local job appears as **Interrupted**. A job accepted by the private gateway keeps running there.

As soon as the owner accepts a cancellation, the worker stops waiting for a slot or drops its provider request, even if another task is saving its answer. The receipt waits for the queue to save the cancellation. An upstream provider can still finish or bill an in-flight request. Retry repeats both passes and can repeat charges.

## Worker routing and storage

The Prime supervisor starts separate planner and worker processes. A custom gateway needs a distinct `RT_WORKER_BASE_URL` for server tasks. Set `RT_WORKER_MODEL` to override the planner model and `RT_WORKER_API_KEY` if needed. Keep upstream credentials on Linux. Standalone desktop Chat Completions workers share the planner endpoint and credential unless a separate worker URL is configured. A separate URL uses only its own key.

Route checks use a fingerprint of the worker destination and model. Managed GGUF includes executable and model file metadata. Desktop-owned Remote inference uses a mode marker. These checks cannot detect a changed account, rotated token or replaced model under the same alias.

- Each queue supports two running tasks, eight waiting and 24 saved records. The limits are 2,048 UTF-8 bytes per objective and 8,192 per answer. Use **Forget** on inactive records to free space.
- **Objectives and final answers are plain text.** The store omits drafts and credentials. Content can itself contain secrets. Backups and provider records may outlive **Forget**.
- One gateway token grants access to the entire queue. Use separate private directories for each owner and token. Rotating a token leaves existing files accessible to the replacement credential. The desktop defaults to `~/Library/Application Support/RealtimeDesktop/Tasks` on macOS and `~/.local/state/realtime-desktop` on Linux. Override with `RT_STATE_DIR`.
- Choose an absolute directory owned by the service user, mode 0700. The owner locks `tasks.lock` and replaces `tasks.json` via `tasks.tmp` with file and directory sync. Files use mode 0600. For retention beyond sandbox expiry, set `RT_GATEWAY_STATE_DIR` on a persistent mounted volume supporting locks, atomic rename and sync. The default sandbox disk can disappear on expiration. A volume preserves files only, so restart the service against it.

## Verify

Run from `desktop/` on a disposable Linux host with Python `websockets`, Chromium, `playwright-core` and `LOCAL_MODEL` pointing to a Whisper model.

```sh
cargo test --locked -p rt-tasks
cargo test --locked -p realtime-desktop remote_tasks
cargo build --locked --release -p realtime-desktop
cargo build --locked --release -p rt-gateway --features asr
python3 tests/recovery.py
setsid --wait python3 tests/launcher_exit.py
python3 tests/server_tasks.py target/release/rt-gateway "$LOCAL_MODEL"
node tests/ui-server-tasks.cjs
```

The CPU checks use loopback fixtures for crashes, authentication, cancellation, stale revisions, recovery and privacy. For real inference, configure the three remote settings against a dedicated gateway with an **empty** store. Run `python3 tests/remote_tasks_preview.py --binary target/release/realtime-desktop`. It kills its preview helper during a synthetic job, checks completion, then retrieves and forgets that task from a fresh profile.
