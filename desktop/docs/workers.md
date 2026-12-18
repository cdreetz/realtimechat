# Background work and recovery

Submit a short objective from **Tasks** or begin a request with “Work in the background on …”. A worker drafts a response, then asks the model to check the draft. These are two separate model requests. The worker has no tools, microphone, desktop controls or foreground history. Two objectives can run concurrently, eight more can wait, and the panel retains up to 24 records. Objectives have a 2,048-byte limit and each accepted answer is limited to 8,192 bytes.

The host owns the queue. Closing the browser leaves work running. **Stop** interrupts the foreground conversation. To stop a worker, use **Cancel** on its row.

The host records each accepted cancellation in memory as it enters the command queue. If that happens before the host starts the worker, the job cannot start, even while the host is saving its running marker. A full queue returns an error. The panel shows **Cancelled** only after the host saves the change. Each attempt checks for cancellation again immediately before its draft and review requests. Cancelling while a draft is in flight blocks the review if the request has yet to start. A late result cannot overwrite a retry. The provider may still finish or charge for a request it received.

## If the host exits

The host commits a running marker before issuing a provider request. Each saved update uses an exclusive process lock, a temporary file, sync, atomic rename and directory sync. Reconnect using the restarted host's new private link and check **Tasks**.

| Last saved state | On restart |
| --- | --- |
| Running, including a draft under review | Marked interrupted. Verify the objective and use **Retry** to submit it again. |
| Queued in **Remote inference**, or switching into or out of that mode | Marked interrupted on every host restart. Verify the server and choose **Retry** to send that objective. |
| Queued with other providers, worker endpoint and model unchanged | Eligible to start when a slot is available. |
| Queued with other providers, worker endpoint or model changed | Held as interrupted until you explicitly retry. |
| Done, failed or cancelled | Restored as saved, without a new request. |
| Forgotten | Absent. Its numeric ID stays retired. |

A host crash can occur after the provider accepts a request and before the result is saved. A retry runs the full task from the beginning and can repeat that charge. The host never infers success from the presence of a running marker. Cancelling an active job prevents late results from overwriting a subsequent retry.

Applying Mac session settings restarts the host. Reconnecting the panel to the same running host leaves the queue alone. In **Remote inference** (`RT_REMOTE_*`), a forwarded port and model alias can stay the same when an SSH tunnel points to a different machine or the token changes. The host therefore requires **Retry** even when those settings look unchanged. Check the tunnel destination and use **Check server** in Session settings before retrying.

## Configuration and privacy

A configured planner enables the worker service. To use a separate service set `RT_WORKER_BASE_URL` to its Chat Completions base URL, `RT_WORKER_MODEL` to the model, and `RT_WORKER_API_KEY` if needed. A separate URL uses its own credential. Without that URL the worker uses the planner's endpoint and credential. A model override alone is supported.

For **Remote inference**, the queue records only a mode marker for routing. It stores no server address, model alias, token or token fingerprint. Other providers use a local fingerprint of the worker URL and model to catch configuration changes. Managed GGUF uses the resolved executable and model paths, device, inode, length and modification time instead of its temporary socket name. Replacing a file can require a manual retry even when the new file has the same name. The app checks this metadata again before a replacement process starts. It does not hash multi-gigabyte weights at launch.

Older stores with only an endpoint string and incompatible fingerprint versions require manual retry of unfinished work. The fingerprint is a change detector. It does not authenticate the provider or detect a different account, rotated credentials or a changed model served under the same name. Use separate state directories for distinct accounts or trust boundaries.

The default directories are `~/Library/Application Support/RealtimeDesktop/Tasks` on macOS and `~/.local/state/realtime-desktop` on Linux. To override, set `RT_STATE_DIR` to a dedicated, absolute directory owned by your user, with mode 0700. The host reserves `tasks.json`, `tasks.tmp` and `tasks.lock`. Files are created with mode 0600. Startup rejects shared, linked or malformed task records. If startup reports a store error, preserve the original directory and verify ownership and permissions before attempting recovery. Only one process can use a directory at once.

**Objectives and saved answers are plain text.** Avoid sensitive input. The host does not retain the draft in the store, and the new format omits the literal endpoint, model name and keys. The content you submit or the model returns can still include sensitive information. **Forget** removes a finished, cancelled, interrupted or failed record from the current store. Backups, filesystem history and provider records can retain previous copies.

## Reproduce the restart checks

From `desktop/` in a disposable build environment with Python 3 and `websockets`, run the following.

```sh
cargo test --locked -p realtime-desktop tasks::tests
cargo build --locked --release -p realtime-desktop
python3 tests/recovery.py
```

The Rust tests cover remote restarts, switching providers on the same forwarded URL and explicit retry against a loopback server. The Python test uses a private temporary directory, a loopback HTTP fixture and a real authenticated WebSocket session. It kills only the host processes it starts. The fixture holds one draft and one review response mid-transfer, checks that foreground streaming continues, and counts every worker request across restarts. It also tests a partial temporary file, model and endpoint changes, cancellation, explicit retry, forgotten IDs and persistence of completed answers. It needs no external models, keys or desktop display.
