# Voice Lab on the custom Qwen4 H200 engine

Choose **H200 v3 · Qwen4-35B-A3B-FP8** in the browser. The native engine runs in the supplied Prime image. Voice Lab uses its streaming Chat Completions endpoint directly. It does not compile or install an inference adapter on v3.

## Native v3 setup

The engine uses the H200 in this sandbox. Bind the model service to loopback because this image does not authenticate model requests. The example sets a one-hour lease. Choose a longer lease at creation time if needed.

```sh
prime sandbox create prime/prime/qwen4-h200:v3 \
  --name qwen4-cua-v3 --gpu-count 1 --gpu-type H200_141GB \
  --cpu-cores 16 --memory-gb 128 --disk-size-gb 200 \
  --timeout-minutes 60 --env HOST=127.0.0.1 --yes \
  -- /usr/local/bin/qwen4-serve
```

On Prime, use the `desktop/` checkout with Rust, the prepared speech environment in `/root/voice`, the CUDA speech gateway running on loopback port 9041, and independent private `~/.rt-lab-token` and `~/.rt-lab-gateway` files. Each contains a separate random 32-byte secret encoded as hex. The stock engine image provides only the model service. Verify readiness with `curl -fsS http://127.0.0.1:8080/health`. The initial checkpoint download can take several minutes.

```sh
umask 077
export RT_LAB_PORT=8125 RT_QWEN_ENGINE=qwen4-h200-v3
nohup bash -ec '
  cargo build --locked --release -p rt-gateway --features voice-lab --bin rt-lab
  bash lab/qwen4/start_lab_v3.sh
' </dev/null >lab-v3-start.log 2>&1 &
```

The startup script checks the engine and checkpoint, speech port and local bind before launching the lab. The lab log and PID go under `target/lab-8125.*`. To enable the API picker, provide `OPENAI_API_KEY_RT` to the launcher process via its private environment after the build. The native path requires no `RT_QWEN_KEY` and sends no authorization header. Only forward the lab over SSH. See [Mac connection instructions](../README.md#running-on-prime).

- The picker keeps its existing model ID in browser preferences. Wire requests use `Qwen/Qwen4-35B-A3B-FP8` on `127.0.0.1:8080/v1/chat/completions`. The image handles chat formatting, image encoding and parsing tool calls.
- Reasoning effort starts at `off`. The checkbox selects `low`. Temperature starts at 0, top P at 1, top K at 0 and repetition penalty at 1. Profiles with previously inactive sampling controls start with these defaults. Save again to retain changes.
- Raw trace shows tool calls with the engine's original IDs. The server restarts at `call_0` each round, so the lab records `client_tool_call_ids` and uses those unique IDs for receipts and history. Reasoning deltas stay separate from the voice output.
- The system message describes an attached screenshot only when the current turn has one. In on-demand mode, the system message tells the model that sharing is active and it can request `view_window`. Both modes offer the same tools. In each case the original user message and the complete system message appear in Raw trace.
- V3 can close a partial tool buffer at the output limit and emit `tool_calls`. A missing count, a count at or above the request limit, or malformed argument JSON blocks the whole batch. Raise **Maximum reply tokens** if necessary.
- Expand **Timing** to inspect engine first token time, image encoding, decode tokens per second and prefix cache hits. End-to-end speech and browser timings use the lab clock. Engine timings overlap them.

## Older v1 and v2 adapters

The adapter calls the v2 engine's native multi-image streaming API, with its sparse attention, CUDA graphs and speculative decoding. Only the v1 fallback applies the local CUDA and image patches described below.

The unmodified `prime/prime/qwen4-h200:v1` startup service on port 8080 handled text, SSE image requests and WebSocket image requests. Its chat handler skipped assistant turns and tool results, and returned text when asked to call a supplied function. A 200 response from that endpoint alone cannot validate Voice Lab.

The lab uses the same checkpoint and Rust/CUDA sources from the image. The private build runs on loopback port 8001. It accepts streaming Chat Completions with a bearer key. Keep both ports private. The browser uses the existing authenticated SSH tunnel to `rt-lab` on port 8123.

- `prompt.rs` encodes the roles, reasoning setting, tool definitions and calls in Qwen4's checkpoint format. Images stay in the original user and tool messages. The adapter explicitly caches the initial text prefix. The v2 engine also manages its own session cache.
- On v1, `multivision.patch` encodes each image independently and scatters its embeddings at the corresponding positions in the same prompt.
- `voice.rs` streams text, timing markers and complete function calls. `tools.rs` requires native call delimiters, parses typed arguments and rejects malformed or truncated calls. The existing lab still owns permissions, input validation, execution and results.
- The adapter implements the [Qwen4 parser](https://docs.vllm.ai/en/latest/api/vllm/parser/qwen4/) transitions for reasoning and native tool starts. A tool can start before reasoning explicitly closes, and an extra end-of-reasoning token in content is ignored. Ordinary text that spells a tool tag cannot start a call. The adapter still checks the complete batch before returning any executable functions.
- On v1, `attention.patch` uses full causal attention and CUDA graphs beyond 2,051 tokens. The v1 sparse path produced inconsistent results on identical screenshot requests. This changes long-context computation. Equivalence to the sparse checkpoint is unverified.
- On v1, `ordering.patch` disables Programmatic Dependent Launch in the four CUDA launch wrappers. This retains CUDA graphs and speculative decoding. In a synthetic test with greedy decoding, identical requests alternated between `draw` and `drag`. Ordered launches made the output repeatable. The specific kernel dependency responsible is still unknown.
- The weights are Qwen4-35B-A3B-FP8 with BF16 dense projections, a five-token speculative draft and the INT4 draft shortlist. The lab accepts up to 10,240 input tokens and 1,024 completion tokens. Reduce **Previous turns with images** if a long conversation hits the input limit.

### Start the older adapter

Use the v2 image on one H200 with 16 CPU cores, 128 GB RAM and a 200 GB disk. The test sandbox kept the image's original startup service alive alongside the lab copy. Both loaded weights on the same H200, leaving about 6.6 GiB free with speech loaded. Do not also start vLLM. Check available memory before changing context sizes.

On Prime, wait for the stock checkpoint download and `/health` on port 8080. Install Rust, the CUDA 12.8 development toolkit including nvcc, a C++ toolchain, patch and Python 3. The tested Rust version was 1.100.1. From the remote `desktop` directory run the following.

```sh
umask 077
nohup bash lab/qwen4/serve.sh </dev/null >/tmp/qwen4-lab.log 2>&1 &
echo $! >/tmp/qwen4-lab.pid
```

The script patches a fresh copy of `/opt/qwen4-h200`. Use `--build-only` to run the build and unit tests without starting another instance. Check readiness with `curl -fsS http://127.0.0.1:8001/health`. The expected profile has `fp8_dense=false` and `spec_k=5`.

Use the existing [Voice Lab startup instructions](../README.md#running-on-prime) for the CUDA speech gateway on 9041, `rt-lab` and the Mac launcher. Skip the vLLM command. Export `RT_QWEN_ENGINE=qwen4-h200` for `rt-lab` and use the same `~/.rt-qwen-key` as the engine. Switching the picker to OpenAI leaves ASR and TTS on Prime.

## Reproduce the window movement failure

Run the following in a private test sandbox from the remote `desktop` directory. The script sends fixed requests directly to the custom engine on loopback. It uses generated screens, a reconstructed prior turn and frozen copies of the lab's tool definitions. It never opens the microphone, connects to a Mac or executes any returned call.

```sh
umask 077
export RT_QWEN_ENGINE=qwen4-h200-v3
nohup python3 -u lab/qwen4/replay.py --runs 7 --check-stability </dev/null >/tmp/qwen4-replay.log 2>&1 &
```

Each JSON line shows the streamed answer, complete parsed function names and arguments, finish status and request time. Each case ends with a count of unique responses and the median time. A repeated error or wrong action counts as stable. Inspect the calls and finish status separately.

- `--case structured` includes a prior assistant plan and a successful clear annotation. The next request asks to move the window up.
- `no-preamble` removes just the prior assistant's text before its tool call. `plain` also rewords the final acknowledgement.
- `tools-only` and `system-only` substitute one part of the updated lab request. `updated` applies both. `updated-no-preamble` also removes the earlier plan.
- `after-drag` shows a simulated drag receipt with a fresh image of the same window 36 pixels higher. Check whether the model recognizes the move or attempts a redundant action.

All variations are confined to the test fixtures. The replay does not change Voice Lab's prompts, history or routing.

### H200 observations on December 22

With sampling off, the original engine returned four `draw` and three `drag` calls on the same structured request. With ordered launches, each of the eight cases gave the same answer on all seven repetitions. These are repeated measurements of fixed inputs. They do not measure success across different tasks.

| Fixture | Pre-tool headings | Observed output | Median request time |
| --- | --- | --- | --- |
| structured | Yes | `draw` with `drag 274,362 274,312` as annotation commands | 541 ms |
| no-preamble | No | `draw` with a pen stroke | 413 ms |
| updated | Yes | `drag` with both endpoints | 557 ms |
| updated-no-preamble | No | `draw` with overlay commands | 450 ms |
| after-drag | No | Incorrectly reported no movement, then failed validation with `bad_control` | 493 ms |

The original `drag` meant mouse-down. The updated definition describes a complete gesture. Both versions expose `draw` for overlay annotations. Even with the updated definition, a claim that a gesture happened is unreliable without the actual call and its result.

### Parser comparison

The table above predates the reasoning-boundary fix. On a separate H200 run, the original output IDs from all eight synthetic cases were passed directly to the checkpoint parser and [vLLM's Qwen4 parser](https://github.com/vllm-project/vllm/blob/05d151f055c07bb6f820f4316b6d8adf73712cba/vllm/parser/qwen4.py). The patched adapter matched vLLM's streaming and non-streaming function names and parsed arguments on two repetitions per case. The checkpoint parser agreed on function names. This compares parsers on the same model output. It does not compare the two inference engines.

The structured case emitted the plan as ordinary answer text, followed by a native `draw` call. The after-drag case emitted an extra `</think>` (248069) immediately before `<tool_call>` (248058). The adapter now accepts that boundary. The resulting request to retry the drag was still incorrect. No mouse actions are executed in this replay.

### Separate tool selection from parser behavior

On v2, two replays of the frozen `structured` request both returned a native `draw` call with a drag string. Two replays each of `updated` and `updated-no-preamble` all returned a destination drag inside `action`. Identical parser results alone do not establish that the model chose the right tool. Inspect the tool schema and actual call before investigating inference.

Use the browser tests below to check the current harness. They verify the user text, call IDs, decoded input gesture, resulting image and next request. The frozen `after-drag` fixture deliberately retains the old unconditional `verified: false` field to reproduce the old input.

## Verify with synthetic input

Run these checks detached on Prime with the lab Python environment active. They use generated images, speech and a simulated Mac input bridge. The direct probes also require requests, Pillow, DejaVu Sans and websockets.

```sh
umask 077
export RT_LAB_PORT=8125 RT_BENCH_MODEL=Qwen/Qwen4-35B-A3B
export RT_QWEN_ENGINE=qwen4-h200-v3 RT_QWEN_EFFORT=off
nohup bash -ec '
  python -u lab/qwen4/check.py
  python -u lab/qwen_effort_check.py
  python -u lab/timing_check.py
  python -u lab/drag_check.py
  RT_DRAG_ONLY=1 python -u lab/drag_check.py
  RT_DRAG_STUCK=1 python -u lab/drag_check.py
  python -u lab/live_controls_check.py
  RT_CLICK_TYPE=1 python -u lab/live_controls_check.py
  python -u lab/chat_check.py
' </dev/null >/tmp/qwen4-lab-check.log 2>&1 &
```

The December 22 H200 run passed all five lab scenarios. In one spoken Save-button test the browser estimated 770 ms to simulated click acknowledgement. The server recorded 352 ms for end detection, 130 ms for final ASR, 1 ms to submit the request with the screen, 235 ms for the complete tool call, and 9 ms for the simulated input round trip. These timings exclude the Mac network path and actual desktop response. The engine reported 400.6 decode tokens/s on one 239-token story. Throughput varies by prompt and draft acceptance.
