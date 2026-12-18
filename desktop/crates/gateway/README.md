# Private inference for Realtime Desktop

The Mac runs the controller, audio I/O, action policy and Accessibility driver. The gateway runs on a dedicated NVIDIA Linux host. It receives speech and planning requests from the Mac and returns transcript revisions, text, proposed tools and speech. It cannot operate the Mac directly. The Mac decides which actions need approval and cancels playback locally when you interrupt.

The [Mac connection guide](../../packaging/macos/README.md#connect-to-a-private-inference-server) explains the SSH tunnel, server check, credentials and preview. For a keyboard-only preview you can skip the server entirely. The Mac's OpenAI mode also works independently of this deployment and requires separate API access.

## Start from the H200 archive

**Private screen questions require a vision-enabled archive and an explicit opt-in.** The [Build 25 archive](../../docs/validation.md#build-25-voice-and-desktop-overlap) predates private vision. Use a matching Build 27 or newer gateway, launcher and client for this mode. Verify the profile and run the synthetic image check below before relying on a new deployment.

| Bootstrap selection | Mac model | Foreground text | Reviewed screenshot |
| --- | --- | --- | --- |
| Default | `qwen` | Private Qwen3 1.7B | Rejected |
| `RT_PRIVATE_VISION=1` | `qwen` | Private Qwen3 1.7B | Separate private Qwen3-VL 4B |
| [Hosted planner](#optional-hosted-planning-with-private-speech-and-workers) | Exact hosted model ID | Prime Inference | Same hosted model if it supports images |

All three managed modes keep Whisper, Piper and the background Qwen worker on the Linux host. Private vision and hosted planning cannot be enabled together.

The private `realtime-inference-linux-sm90.tar.gz` bundle contains the compiled Linux services, runtime scripts, checksums and dependency notices. It excludes tokens, weights and Python packages. Use the matching SHA-256 from a trusted source. The Mac app itself is in a separate ZIP.

Choose a new, dedicated Prime H200 sandbox with image `nvidia/cuda:12.8.1-devel-ubuntu22.04`. An earlier text-only deployment used 8 CPUs, 20 GB RAM and 40 GB disk. Set a timeout suitable for your session. The sandbox needs root access and outbound downloads for packages and model weights.

### Deploy from the Mac

From `desktop/`, set `SANDBOX_ID` to the existing sandbox and `TRUSTED_SHA256` to the expected archive digest from your trusted build. Use the signed-in Prime CLI. The following command enables private vision. Omit `--private-vision` for the smaller text-only installation.

```sh
python3 packaging/macos/provision.py "$SANDBOX_ID" \
  --archive dist/realtime-inference-linux-sm90.tar.gz --sha256 "$TRUSTED_SHA256" --private-vision
python3 packaging/macos/provision.py "$SANDBOX_ID" --status
python3 packaging/macos/connect.py "$SANDBOX_ID" --server-tasks --check-only
```

The first command checks the archive locally, reserves a fresh runtime, uploads the Linux bundle, verifies the digest and file manifest on the H200, and starts installation detached. The second reports the stage. Bootstrap can take several minutes. Only the last command checks authenticated readiness. Omit `--check-only` to open the Mac preview with server tasks enabled.

For private vision, look for **Qwen3-VL-4B-Instruct Q4_K_M** in the connection output, or **Ready · Private vision** after **Check server** in Session settings. A successful check of the `qwen` alias alone also occurs on text-only installations. If the vision label is absent, verify the archive version, installation option and authenticated profile before sharing anything.

The installer refuses existing deployment paths. If installation stops, check `/root/rt-start.log` privately on the sandbox. Preserve any needed files before replacing the sandbox. Quitting the Mac app leaves the sandbox running and billed.

### Manual installation

For a manual installation instead, start from `desktop/dist` on the Mac. Use the trusted build digest on both machines. Upload only the Linux bundle.

```sh
archive=realtime-inference-linux-sm90.tar.gz
printf '%s  %s\n' "$TRUSTED_SHA256" "$archive" | shasum -a 256 -c - &&
  prime --plain sandbox upload "$SANDBOX_ID" "$archive" "/root/$archive"
```

On that Linux host, set `TRUSTED_SHA256` independently from the trusted build and use an empty destination. Install missing prerequisites there. The following example assumes the image runs as root. For private vision, set `export RT_PRIVATE_VISION=1` before running this block. Leave it unset for ordinary text-only or hosted planning.

```bash
cd /root
umask 077
nohup bash -ec '
  printf "%s  %s\n" "$1" realtime-inference-linux-sm90.tar.gz | sha256sum --strict -c -
  tar xzf realtime-inference-linux-sm90.tar.gz
  cd realtime-inference-linux-sm90
  sha256sum -c --quiet SHA256SUMS
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y --no-install-recommends ca-certificates curl python3.10 python3.10-venv diffutils util-linux libgomp1
  exec packaging/prime/bootstrap.sh
' install "$TRUSTED_SHA256" >"$HOME/rt-start.log" 2>&1 </dev/null &
echo $! >"$HOME/rt-start.pid"
```

The bootstrap script creates a private gateway token, provisions the CUDA voice environment, verifies model digests and starts the service. Check `tail "$HOME/rt-start.log"`. The launch message precedes model loading. Check availability from the Mac using `python3 packaging/macos/connect.py "$SANDBOX_ID" --check-only` from `desktop/`. Omit `--check-only` to open the app in preview. This connection method needs no pasted credential. Quit the app to close the tunnel. **Closing the tunnel leaves the sandbox running.** When finished, terminate the dedicated test sandbox through Prime.

On an existing host with an intact installation, start only `packaging/prime/bootstrap.sh` under a supervisor from the extracted directory. Keep the installation at the original absolute path. The installer refuses to overwrite an incomplete voice environment or a mismatched model. Check the failure and preserve any needed files before rebuilding in a fresh directory.

### Private screenshot model

The verified bootstrap downloads Qwen3-VL-4B-Instruct Q4_K_M and its F16 image projector only when opted in. The [weight verifier](../../packaging/prime/models.sh) pins both downloads to revision `1cd86afb9a95c410a6038ab3b40d8b578c892266` and checks their individual SHA-256 digests. Allow about 3.3 GB extra storage. Cached files are rechecked on restart. Use the [packaged supervisor](../../packaging/prime/README.md) with no custom executable, model, provider or `RT_VISION_*` overrides.

The client sends the public model name `qwen` and requires `rt_private_vision: true` for a private screenshot. Only the private profile accepts this field, and only for a single image question. The gateway removes the field before forwarding. Replacing a managed gateway with a hosted or older configuration causes an existing private review to fail closed. Build 26 was a test version without this field. The gateway sends only a valid, isolated streaming image question to `qwen-vision` on loopback port 8089. It has one dedicated request slot. A busy slot returns HTTP 429. Failure never reroutes the image to text chat, a worker or a hosted provider. Keep the vision listener private.

In preview, the Mac never captures the screen. In live mode, first approve a single main-display capture, then review the image and approve sharing it with the named destination. The Mac sends the reviewed image and question without chat history or tools. The answer can be spoken. The gateway checks authorization and the request format. It cannot verify UI consent on behalf of another client that holds the token.

The request must contain a system message up to 2,048 UTF-8 bytes and one user message with a question up to 1,024 bytes followed by a single inline base64 JPEG. Limits are 360 KiB of JPEG data, 1,536 pixels per side and 512 KiB for the entire HTTP body. External URLs, local paths, history, tools and non-streaming image requests are rejected.

Only the vision process runs with `--no-cache-prompt --cache-ram 0`. It has no configured media directory, disk prompt cache or web UI. The gateway marks streamed answers `Cache-Control: no-store`. The model still processes the image in memory. Cache controls do not guarantee immediate memory erasure. Trust the host operator and use an isolated sandbox.

### Optional hosted planning with private speech and workers

The packaged gateway uses private Qwen by default. For a hosted foreground planner, configure the following on Linux **before** starting the same bootstrap command. Start with a dedicated Prime Inference key in an owner-only regular file (0400 or 0600). Use an absolute path and a credential separate from the gateway token. Keep the key out of commands, saved images, logs and the Mac app.

```sh
export RT_PRIME_CHAT_MODEL=openai/gpt-oss-20b
export RT_PRIME_API_KEY_FILE=/run/secrets/prime-inference
# If the account needs team routing, also set RT_PRIME_TEAM_ID.
```

Unset `RT_CHAT_MODEL` and direct upstream overrides before using this mode. The supervisor starts the private Qwen worker, skips the local foreground model and fixes the foreground URL to Prime Inference. Recognition and synthesis stay on the GPU host. Partial and committed transcripts, relevant conversation and tool results can go to Prime Inference, including speculative calls later cancelled. Requests may incur charges. The private worker receives background objectives. Configure the Mac with the exact foreground model name.

```sh
python3 packaging/macos/connect.py "$SANDBOX_ID" --model openai/gpt-oss-20b --server-tasks --check-only
python3 packaging/macos/connect.py "$SANDBOX_ID" --model openai/gpt-oss-20b --server-tasks
```

A successful health check confirms model discovery and worker availability. Test an actual question as well. Changing to private planning requires restarting the gateway without `RT_PRIME_CHAT_MODEL`, `RT_PRIME_API_KEY_FILE` and `RT_PRIME_TEAM_ID`, then selecting `qwen` on the client.

For a screen question, replace the text model above with `google/gemma-4-26b-a4b-it` in the server configuration and both `--model` arguments. This changes all foreground planning. Use the manual bootstrap path for hosted planning. The one-command deployment defaults to private Qwen. The Mac Rust session read the synthetic review card through direct Prime Inference. End-to-end hosted image forwarding through a deployed gateway remains unverified.

From a source checkout on that private gateway, `python3 -I -B tests/hosted_vision.py --hosted` checks the exact profile, worker rejection of images, a private text request and one billable question about the bundled synthetic card. Use `--self-test` for an offline response parser check. The [private GPU check](#verification) uses the local model only.

## Prepare a Prime GPU sandbox from source

Run these commands on a private Linux GPU host from the repository's `desktop/` directory. For the sm90 archive, target x86-64 Ubuntu 22.04 with an H200 and a CUDA 12.8 development image. Use persistent storage for the build and weights when reusing the same GPU architecture. Keep secrets off build hosts and out of saved images.

The build needs the CUDA toolkit and driver, Rust with Cargo (tested with 1.97.1), a C++ compiler, CMake, Ninja, libclang, Git, curl, OpenSSL, Python 3.10 with venv, and CA certificates. Confirm `nvidia-smi` and `nvcc --version` work. Put the toolkit's bin and lib64 directories on the paths used by the following commands.

```bash
umask 077
export PATH="/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$HOME/rt"
nohup bash packaging/prime/build.sh >"$HOME/rt/build.log" 2>&1 </dev/null &
nohup bash packaging/prime/models.sh "$HOME/rt/models" >"$HOME/rt/models.env" 2>"$HOME/rt/models.log" </dev/null &
nohup bash packaging/prime/voice.sh "$HOME/rt/voice" >"$HOME/rt/voice.log" 2>&1 </dev/null &
```

Check each log and confirm all three jobs have succeeded before starting the service. The build prints two output paths when done. It compiles a pinned llama.cpp server and the Rust gateway for the selected CUDA device. `RT_BUILD_JOBS` defaults to four. The first build takes minutes. The voice installer creates a new isolated Python directory and writes `voice.env` after checking the CUDA libraries. Reuse a successful install. To retry a failed install, choose a fresh directory.

For the H200 archive, install `patchelf` on the build host and run `packaging/prime/package.sh` from `desktop/` after compilation. Find the tarball and its SHA-256 in `target/packages/`. When only the Rust service or scripts changed, `packaging/prime/package.sh --reuse-llama /path/to/prior-sm90.tar.gz TRUSTED_SHA256` reuses the pinned llama.cpp binaries and notices from a previously verified build of this project. Supply the digest independently of the file. The packager verifies its contents and commit before copying libraries. It replaces the gateway and scripts and generates new Rust notices and checksums. Always test the new package on real GPU hardware.

The packager removes build-directory library paths. It requires a CUDA gateway, an sm90 llama.cpp build and no embedded browser assets.

When repackaging on a CPU builder with the CUDA development image, check `ldd target/release/rt-gateway` first. If only `libcuda.so.1` is missing, add the image's NVIDIA compatibility directory `/usr/local/cuda/compat` to `LD_LIBRARY_PATH` for the packaging command. Keep it out of the archive. This covers the loader check only. GPU validation still requires an actual device.

The [weights script](../../packaging/prime/models.sh) verifies SHA-256 for Qwen3 1.7B Q8_0, Whisper small.en and the Piper LJSpeech medium voice and configuration. It refuses to replace unexpected files. Set `RT_WHISPER_VARIANT=base.en` when running the script to select base.en instead. The [streaming test](ASR.md) covers the original base.en configuration. Check the licenses for your intended deployment. These are evaluation models. See the [recognition limits](../../docs/acoustic.md) and [measured results](../../docs/validation.md).

## Start and stop the service

Use a private directory owned by the service account. Provision the client and server with the same random token through a secure channel. Do not put it in command arguments, logs, Git or a public URL. The following example creates a new token once on Linux.

```bash
umask 077
export RT_GATEWAY_TOKEN_FILE="$HOME/rt/gateway.token"
( set -C; openssl rand -hex 32 >"$RT_GATEWAY_TOKEN_FILE" )
```

For each launch, in a fresh Linux shell in `desktop/`, set the following values. If you selected another CUDA device for the build, set `CUDA_VISIBLE_DEVICES` consistently.

```bash
umask 077
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source "$HOME/rt/models.env"
source "$HOME/rt/voice/voice.env"
export RT_GATEWAY_TOKEN_FILE="$HOME/rt/gateway.token"
export RT_LLAMA_SERVER="$PWD/target/prime/llama-build/bin/llama-server"
export RT_CHAT_MODEL=qwen
nohup bash packaging/prime/serve.sh >"$HOME/rt/service.log" 2>&1 </dev/null &
echo $! >"$HOME/rt/service.pid"
```

These `serve.sh` instructions start text-only inference from source. Private vision requires the verified archive bootstrap. The supervisor requires an owner-only token file (0400 or 0600). The Mac connection helper expects the bootstrap format of 64 hex digits plus a newline and mode 0600. The gateway binds to 127.0.0.1 on port 9041. The two private llama.cpp processes bind to loopback ports 8087 and 8088 with distinct, temporary credentials. The gateway requires CUDA for this launcher. Whisper initializes the device and Piper checks a real CUDA convolution before the gateway binds. The supervisor stops sibling processes on a crash and logs the failed role and exit status. The supervisor itself needs an external service manager for automatic restart.

The supervisor checks each child’s loopback HTTP response without a token. It allows up to 180 seconds for startup, then stops the group after three consecutive failed probes. Each probe has a two-second deadline followed by a five-second interval. These checks detect a stalled HTTP listener. A model can still stall while its HTTP health endpoint responds. The launcher requires a fixed gateway port from 1 to 65535.

Check readiness without exposing the credential in the process list.

```bash
printf 'header = "Authorization: Bearer %s"\n' "$(cat "$RT_GATEWAY_TOKEN_FILE")" |
  curl --disable --noproxy '*' -fsS --max-time 6 -K - http://127.0.0.1:9041/v1/health
```

An authenticated HTTP 200 with `status` set to `ready` means all configured model aliases were found. The private vision profiles are `prime-vision-small-en-v1` and `prime-vision-base-en-v1`, both with `model` set to `qwen`. The server reports this profile. It is not an independent attestation of the host or weights. Test actual inference separately.

To stop a source launch, check that the PID still belongs to the supervisor, then send `kill -TERM "$(cat "$HOME/rt/service.pid")"`. The archive instructions use `$HOME/rt-start.pid` instead. The supervisor stops the model and speech process groups, reaps descendants and removes ephemeral credentials. Destroy the sandbox or stop billing when finished. Keep each instance private. Never include task stores or tokens in a shared image. A new token for the same store still exposes all of its contents.

## Connect the Mac

Use SSH forwarding for a private Prime sandbox. Forward only the gateway. Keep the session open for the duration of the test.

```sh
prime --plain sandbox ssh "$SANDBOX_ID" -- -N -L 127.0.0.1:19041:127.0.0.1:9041 -o ExitOnForwardFailure=yes
```

Choose **Session settings → Remote inference** in the Mac app. Enter `http://127.0.0.1:19041/v1`, the gateway token and `qwen`. Use **Check server** and **Apply and restart**. Leave live control disabled for preview. A remote HTTPS deployment needs a trusted TLS proxy with WebSocket upgrades and unbuffered streaming. The gateway is single-user and has no built-in TLS or tenant isolation. Keep the raw ports private.

The CLI equivalent is `RT_REMOTE_BASE_URL`, `RT_REMOTE_API_KEY` and `RT_REMOTE_MODEL` together. Do not mix local model variables, separate provider settings or `--api` with this route. The SSH tunnel closes on disconnect. The Mac helper stores tasks by default. Select **Save and run background tasks on this server** or set `RT_REMOTE_TASKS=server` to keep tasks running independently of the client.

### Gateway storage

The bundled bootstrap sets `RT_GATEWAY_STATE_DIR` to `$HOME/rt/tasks` by default. In a source deployment, set this variable before running the supervisor to enable the queue. Use an absolute, owner-only directory and a dedicated worker URL separate from the streaming planner. The gateway waits up to 90 seconds for that worker to report its configured model before recovering any queue.

The single bearer token authorizes every item in this directory. Objectives and reviewed answers stay in plain text until forgotten. Choose an empty directory per account. To retain results beyond sandbox expiry, mount private persistent storage that supports file locks, atomic replacement and sync. The supervisor never copies this directory into the temporary model homes. See [recovery and verification](../../docs/workers.md).

## Service contract

All requests require one bearer credential. Browser-originated requests and redirects to other providers are rejected. Speech and chat can contain private context. Limit access to the service account and review the [data flow](../../packaging/macos/README.md#what-the-server-receives).

| Route | Behavior |
| --- | --- |
| GET `/v1/health` | Checks foreground, worker and private vision model IDs in parallel when configured. A failed lookup gives 503. A configured queue adds `server_tasks` to the body. A failed writer sets it to false without disabling speech. |
| GET `/v1/tasks` | Returns the private snapshot with an instance identifier and revision. A matching ETag yields 304. |
| POST `/v1/tasks` | Accepts an exact snapshot revision and one submit, cancel, retry or forget request. Stale revisions get 409. A missing queue returns 404 and a failed writer returns 503. Refresh before deciding whether to retry. |
| WS `/v1/realtime?intent=transcription` | Streams signed 16-bit mono 24 kHz speech, cumulative partial text and one final per commit. Segment IDs start at 1 on each connection. Stale revisions cannot open another turn. |
| POST `/v1/chat/completions` | Routes streaming text, non-streaming jobs and eligible image questions to fixed upstreams. Four foreground permits, two shared worker permits and one separate private vision permit when enabled. Hosted images use foreground capacity. Up to two additional worker requests can wait five seconds. |
| WS `/v1/realtime?model=voice` | Accepts one phrase at a time. Returns binary 24 kHz PCM and a terminal event. Closing a socket cancels delivery. See [Piper](../../docs/piper.md). |

An upstream HTTP 429 temporarily pauses new completion requests to that provider within the gateway process. The gateway returns 429 immediately with the remaining whole seconds rounded up. It limits a single numeric `Retry-After` value to 1–60 seconds and uses one second for missing, ambiguous or nonnumeric values. A separately configured worker stays available. Requests already sent upstream may continue. Health checks and local capacity limits are independent.

The chat relay allows up to 4 MiB per response. Foreground and private vision requests have a 25-second budget and worker requests have 90 seconds, including time spent waiting for headers. A client that stops reading loses its upstream stream and slot when that budget expires. A disconnect releases both immediately. An incomplete stream is an error. Closing the connection cannot guarantee that a hosted provider stops computing or billing.

For an API planner behind the gateway, run the gateway binary directly with `RT_REQUIRE_CUDA=1`, `RT_GATEWAY_TOKEN` injected by a secret manager, the speech paths above and an HTTPS `RT_CHAT_BASE_URL`, `RT_CHAT_MODEL` and provider-specific `RT_CHAT_API_KEY`. The provider must support the models endpoint, streamed Chat Completions, tool calls and the desktop request parameters. To isolate workers use `RT_WORKER_BASE_URL`, `RT_WORKER_MODEL` and `RT_WORKER_API_KEY`. If the worker URL is absent both roles use the planner. The Mac receives only the gateway token. External API compatibility requires a separate provider check.

## Verification

On the private H200, run the [synthetic acceptance check](../../tests/gateway_vision.py) from a matching `desktop/` source tree using a Python 3.10+ test environment with `websockets>=15`. It reads the gateway token from `$HOME/rt/gateway.token`, connects only to loopback port 9041 and expects the default server task store. The script and fixtures are separate from the binary archive.

```sh
python -I -B tests/gateway_vision.py --private-vision
```

This checks the authenticated vision profile, a streamed answer about a pinned synthetic card, rejection of that card on the worker route, text chat, a worker response, Piper audio and a paced Whisper transcription. It needs no screen, microphone or hosted credentials. Omit `--private-vision` on the default package to check that both routes reject the image. A health check alone cannot establish image recognition quality.

The Linux suite also holds four HTTP clients open without reading their responses. It checks independent worker access, admission before the deadline and recovery of all four slots after 25 seconds. To repeat this one check on the isolated test host, run `python3 tests/gateway_stall.py target/release/rt-gateway /tmp/tiny.en.bin` from `desktop/`. Exit 1 means a capacity failure and exit 2 means an incomplete test.

`sh tests/verify.sh` with `LOCAL_MODEL` set runs CPU integration, authentication, cancellation and supervisor failure tests on a disposable Linux host. A standard CUDA build can run its GPU transcription check with the paths below. Use a synthetic 24 kHz signed little-endian mono PCM speech file. Set `CARGO_TARGET_DIR` to the architecture-specific cache when using the packaged build script.

```bash
export CARGO_TARGET_DIR="$PWD/target/prime/cargo-sm90"
export RT_TEST_WHISPER_MODEL="$RT_WHISPER_MODEL"
export RT_TEST_PCM24=/path/to/synthetic-speech.pcm
cargo test --locked --release -p rt-gateway --features cuda --lib real_stream_recognition -- --ignored --nocapture
```

For spoken Stop validation, run `python3 tests/remote_stop.py` from `desktop/` on a Linux preview client with the same remote environment, eSpeak NG, SoX, Python websockets and the release desktop helper. It requires each of five synthetic phrases to disable the microphone and clear audio twice.

To use the packaged Mac helper, generate the five clips on a Debian 12 test host with `python3 tests/remote_stop.py --write-clips /tmp/stop-clips`. Copy that directory to the Mac. Run the following in the private test environment with the gateway settings above. The test checks the clip hashes before opening the helper.

```sh
python3 tests/remote_stop.py --clips /tmp/stop-clips \
    --binary "dist/Realtime Desktop.app/Contents/Helpers/realtime-desktop"
```

### Speech disconnection and latency

The private recognizer accepts an idle connection before speech. Once audio arrives, eight seconds without more audio or a valid commit invalidates the fragment. Ping and Pong frames cannot keep a partial instruction alive. A committed segment has its own model deadline. The controller [discards interrupted speech](../../docs/ui.md#if-private-speech-recognition-drops).

Each partial transcript carries a top-level integer `decoded_samples`. It counts the cumulative 24 kHz input samples in this decoder invocation, including preroll and silence. It excludes PCM that arrived while the invocation ran. Counts restart for each segment and cannot exceed 600,000 samples (25 seconds). The value measures audio progress even when text repeats. It makes no claim about voice activity or confidence. Final transcripts omit the field. Older servers omit it on partials too, so clients should treat missing progress as unknown.

While Whisper works on a provisional transcript, the gateway buffers incoming audio. Once more than 12,000 additional samples are waiting, or a commit arrives, the gateway signals cancellation for that partial. Exactly 500 ms of waiting audio is still eligible. The next pass uses the full accumulated segment, including the buffered audio. The final pass has its own deadline. [The comparison test](../../tests/asr_cancel_compare.py) separates steady input from delayed bursts and verifies the final words in both cases.

The ordinary preview regression `python3 tests/speech_recovery.py` exercises disconnects, a blackholed socket, late responses, a pending action, an independent worker and terminal authorization failures against controlled peers.

For a real decoder test, start a dedicated gateway with `RT_GATEWAY_PORT=9042`. In the same disposable Linux guest run `python3 tests/cut_asr.py --listen 9041 --gateway 9042 --seconds 180` under a supervisor. Use a private tunnel to port 9041 and run `python3 tests/remote_action.py HELPER PCM --expect-recovery` on the client using its pinned synthetic clip. The relay closes the first recognition socket immediately after forwarding the first nonempty partial. The probe checks for a quiet pause, a fresh utterance on the same mic grant, three ordered preview actions and no replay. The relay makes one cut per invocation. Never insert it into a user session.

For synthetic CPU measurements, add `--features asr-timing` when building `rt-gateway`. This test feature enables recognition and writes a numeric JSON row per completed decode to stderr. For a CUDA diagnostic build use `--features cuda,asr-timing`. The ordinary CUDA bundle omits these diagnostics. Socket-relative times include the first PCM, eligibility and completion. Other durations split model lock, scheduling, decode, join and send. `pending_ms` tracks queued audio. A provisional decode more than 500 ms behind is marked stale and withheld. The rows exclude audio, tokens, transcript text and credentials.

For synthetic tests under the supervisor, use the [private trace and paired action probe](ASR.md#diagnose-slow-partials-with-synthetic-audio). It records numeric pass timings in a new owner-only file and pairs each nonempty partial with its client observation while keeping ordinary child logs suppressed.

For repeated turns use the [continuous test](../../docs/continuous.md) from a separate Linux preview client. Its loopback measurements exclude Mac network time, device capture and audible playback.
