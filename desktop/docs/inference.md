# Running the voice and model streams

The Rust service runs its own turn scheduler, acoustic activity detector, incremental command parser and statistical intent model. It uses whisper.cpp for local English transcription. A Chat Completions service handles general requests and workers. A separate output stream uses either OpenAI Realtime or a supervised Piper ONNX process. This is a hybrid runtime. The project does not implement Whisper, transformer or ONNX tensor kernels from scratch.

## Mac client with remote inference

For a Mac controlling its own desktop and a separate Linux NVIDIA server, use the [gateway guide](../crates/gateway/README.md) and the [Mac connection instructions](../packaging/macos/README.md#connect-to-a-private-inference-server). The remaining sections describe optional standalone configurations.

## Self-hosted setup

The Linux verification environment used the following software on a 12-vCPU host.

| Stream | Backend |
| --- | --- |
| Input | 24 kHz mono signed PCM in 20 ms frames, local Whisper tiny.en or base.en |
| Foreground | llama.cpp at commit `3ea58b123c87a5a9f414fd9cd7476092655e6b8f`, Qwen3 1.7B Instruct Q8_0 |
| Background | A second llama.cpp server for two concurrent draft and review jobs |
| Voice | Python 3.11, piper-tts 1.9.2, ONNX Runtime 1.32.0, en_US-ljspeech-medium |

### Let the app run the local models

Build the Rust executable with `--features local-asr` for Whisper. Install a trusted llama-server matching the revision above, a GGUF model with streamed tool support and, for local replies, [Piper and its voice files](piper.md). Start with a clean environment. The executable and weights run under your account. This is process management, not a sandbox for untrusted models.

```sh
export RT_LLAMA_SERVER=/opt/llama/bin/llama-server
export RT_GGUF_MODEL=/models/agent.gguf
export RT_WHISPER_MODEL=/models/ggml-base.en.bin
export RT_PIPER_PYTHON=/opt/piper/bin/python3
export RT_PIPER_MODEL=/models/en_US-ljspeech-medium.onnx
./target/release/realtime-desktop
```

The example starts in preview. Use `--live` on the intended desktop after checking preview. The two model paths work independently of the speech settings. With `--api`, the local planner and workers stay local and OpenAI can handle speech input or output for which you have no local override. Leave out `--api` for the fully local setup. Do not combine the two paths with `RT_CHAT_BASE_URL`, `RT_CHAT_MODEL`, `RT_CHAT_API_KEY`, the three corresponding `RT_WORKER_*` variables, `RT_WARM_PLANNER` or `--warm-planner`.

The planner has three slots and four CPU threads. Workers share a separate two-slot, two-thread server. It stays on standby until the first submitted, retried or recovered job needs the model. The first job pays the cold-load cost. Viewing completed jobs leaves the worker unloaded. Budget for two copies of the weights, attention caches, speech and the desktop. The tested llama.cpp build supports Unix sockets, `--load-mode none`, `--no-slots`, `--no-ui`, `--jinja` and `--reasoning off`. The app assigns each process a private 0700 directory, clears inherited credentials and disables HTTP proxies, redirects and automatic request retries for the model clients.

The panel shows the two services independently. The planner prepares the fixed tool and conversation prompts before accepting user content. Native window commands can run while that happens. Requests waiting for a model time out after 90 seconds. Stop cancels a waiting foreground request. Cancel a background job in its own row.

Three consecutive failed health probes or a process exit trigger a restart of that role. The supervisor allows three consecutive unsuccessful starts or short runs, with 250 and 500 ms between attempts. A full minute of healthy service resets the count. A changed model or executable blocks restart. After a failure, verify paths, permissions, free memory and server compatibility, then restart the app. An in-flight request can fail and is never automatically replayed. See [task recovery](workers.md).

### Run separate HTTP servers

Use trusted weight files and check their terms before distribution. Weights, Python and llama.cpp are separate. On the model host, serve the model with the following settings. Keep these unauthenticated test endpoints on loopback in an isolated environment. The port numbers are examples.

```sh
# Foreground service
llama-server --host 127.0.0.1 --port 8087 --model /models/agent.gguf --alias qwen \
  --threads 4 --threads-batch 4 --parallel 3 --ctx-size 16384 --jinja --reasoning off --no-ui
# Separate worker service
llama-server --host 127.0.0.1 --port 8088 --model /models/agent.gguf --alias qwen \
  --threads 2 --threads-batch 2 --parallel 2 --ctx-size 8192 --jinja --reasoning off --no-ui
```

Build the Rust executable with `--features local-asr`. For voiced replies, install `piper-tts==1.9.2` in an isolated Python environment and place the voice's JSON configuration beside the ONNX file as `en_US-ljspeech-medium.onnx.json`. In the desktop service environment, use absolute paths.

```sh
export RT_WHISPER_MODEL=/models/ggml-tiny.en.bin
export RT_CHAT_BASE_URL=http://127.0.0.1:8087/v1 RT_CHAT_MODEL=qwen
export RT_WORKER_BASE_URL=http://127.0.0.1:8088/v1 RT_WORKER_MODEL=qwen
export RT_PIPER_PYTHON=/opt/piper/bin/python3
export RT_PIPER_MODEL=/models/en_US-ljspeech-medium.onnx
# Once per newly started model server, before accepting speech.
./target/release/realtime-desktop --warm-planner
./target/release/realtime-desktop
```

Omit the Piper variables for text-only replies. The Piper child receives framed text on stdin and emits 24 kHz PCM. It runs with a cleared environment in isolated Python mode, caps ONNX CPU threads and stays loaded across completed turns. On interruption, the [Piper supervisor](piper.md) discards audio for the old turn. It gives the in-flight request 120 ms to drain before replacing the worker. When local recognition and output are configured they take priority over the corresponding OpenAI streams.

Use `--live` to allow changes to the host desktop. On Linux the process needs the intended X11 and accessibility sessions. On macOS, use the [bundle guide](../packaging/macos/README.md). A model server on a different machine needs a protected endpoint and its own authentication. Only the Rust process on the target desktop interacts with windows.

## Routing and failure behavior

- A native grammar handles supported early actions after two agreeing hypotheses and a boundary. A small trained classifier can resolve additional final requests. The driver restricts the tools offered and accepted on every request, including retries. Negation, quoted examples and indirect speech normally route to conversation without tools. Questions about open windows can request a summary. The heuristic covers English only and can misunderstand speech. A malformed or interrupted model tool stream fails closed.
- For a self-hosted server, `--warm-planner` makes two requests with fixed text and exits. Add `--live` for the live tool prefix. This mode opens no control socket, reads no saved tasks and cannot execute actions. Both requests can incur charges. A successful response does not guarantee a cache hit.
- `RT_WARM_PLANNER=1` sends one extra fixed greeting with tool definitions at launch, with a one-token output budget. It can incur charges. A cold CPU server can take several seconds to process this request while an incoming conversation waits. Leave it unset when using the separate warm-up command. Changes to provisional input can also cause extra inference work.
- A worker uses the same client and credentials as the planner unless `RT_WORKER_BASE_URL` is set. A separately configured destination uses only `RT_WORKER_API_KEY`. The host never forwards a foreground key to a different worker URL. A changed worker endpoint or model interrupts saved queued items until explicitly retried. See [worker recovery](workers.md).
- Up to two workers run, eight wait and 24 records are retained. Objectives are limited to 2,048 bytes and final outputs to 8,192 bytes. **Forget** makes room. The queue is locked to one process and uses an atomic replacement file with user-only permissions. Choose a private absolute `RT_STATE_DIR` to override its location. The state is unencrypted. Do not use secrets as task objectives.
- Reconnecting restores task state. Restarting interrupts running items. A desktop-owned queue using the private gateway also interrupts queued items, because a tunnel may now point elsewhere. [Server-owned jobs](workers.md) can continue with the Mac disconnected. The gateway requires explicit retry for interrupted attempts and for queued work when the worker route changes. Other routes resume queued items at the same destination. Cancelling drops the outstanding request and suppresses late results. Provider-side computation or billing can continue.

## Verifying real services

For sustained speech, use the [continuous voice test](continuous.md) after preparing both model servers. It keeps one microphone connection open across repeated questions, follow-ups, background work and interruptions. The recorded runs use base.en and the preview planner prefix.

The following runs against the configured models. It synthesizes the spoken input, checks the spoken answer and live tool stream, starts two background tasks, restarts the process, verifies persisted answers and removes only its temporary test data. The default mode is preview. The Linux harness creates a fresh virtual display and checks the actual Calculator window. Use it only on an isolated test host.

```sh
python3 tests/providers.py
sh tests/providers.sh --repeat 8
sh tests/providers.sh --repeat 8 --overlap-ms 800
```

For a billable OpenAI-only preview check, use a fresh environment with the key and no provider overrides. Use `python3 tests/providers.py --api`. This path needs working transcription, Chat Completions tool use and Realtime audio access. An API fixture or a successful local model run cannot establish that the hosted models work.

## Hosted planner smoke test

With a trusted Chat Completions endpoint, set `RT_CHAT_BASE_URL` and `RT_CHAT_MODEL`. Supply `RT_CHAT_API_KEY` through a private runtime environment if needed. Run `python3 tests/cloud_planner.py` on an isolated test host. The helper sends a synthetic Calculator instruction with a single permitted launch target and summarizes the simulated result locally. Expect one billable request. The check uses a temporary task store, requires preview mode and verifies the exact action, final reply and request count. It does not test speech or a real window.
