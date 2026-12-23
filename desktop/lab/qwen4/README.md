# Voice Lab on the custom Qwen4 H200 engine

Choose **H200 · Qwen4-35B-A3B-FP8** in the browser. Leave **Sampling → Reasoning effort** off for the fastest response. A saved A/B preset can turn it back on. In testing, low effort sometimes used the entire reply budget before producing a tool call. The other sampling controls are disabled because this engine uses greedy decoding.

## What runs on Prime

Use `prime/prime/qwen4-h200:v2` for new deployments. The adapter calls the v2 engine's native multi-image streaming API, with its sparse attention, CUDA graphs and speculative decoding. Only the v1 fallback applies the local CUDA and image patches described below.

The unmodified `prime/prime/qwen4-h200:v1` startup service on port 8080 handled text, SSE image requests and WebSocket image requests. Its chat handler skipped assistant turns and tool results, and returned text when asked to call a supplied function. A 200 response from that endpoint alone cannot validate Voice Lab.

The lab uses the same checkpoint and Rust/CUDA sources from the image. The private build runs on loopback port 8001. It accepts streaming Chat Completions with a bearer key. Keep both ports private. The browser uses the existing authenticated SSH tunnel to `rt-lab` on port 8123.

- `prompt.rs` encodes the roles, reasoning setting, tool definitions and calls in Qwen4's checkpoint format. Images stay in the original user and tool messages. The adapter explicitly caches the initial text prefix. The v2 engine also manages its own session cache.
- On v1, `multivision.patch` encodes each image independently and scatters its embeddings at the corresponding positions in the same prompt.
- `voice.rs` streams text, timing markers and complete function calls. `tools.rs` requires native call delimiters, parses typed arguments and rejects malformed or truncated calls. The existing lab still owns permissions, input validation, execution and results.
- The adapter implements the [Qwen4 parser](https://docs.vllm.ai/en/latest/api/vllm/parser/qwen4/) transitions for reasoning and native tool starts. A tool can start before reasoning explicitly closes, and an extra end-of-reasoning token in content is ignored. Ordinary text that spells a tool tag cannot start a call. The adapter still checks the complete batch before returning any executable functions.
- On v1, `attention.patch` uses full causal attention and CUDA graphs beyond 2,051 tokens. The v1 sparse path produced inconsistent results on identical screenshot requests. This changes long-context computation. Equivalence to the sparse checkpoint is unverified.
- On v1, `ordering.patch` disables Programmatic Dependent Launch in the four CUDA launch wrappers. This retains CUDA graphs and speculative decoding. In a synthetic test with greedy decoding, identical requests alternated between `draw` and `drag`. Ordered launches made the output repeatable. The specific kernel dependency responsible is still unknown.
- The weights are Qwen4-35B-A3B-FP8 with BF16 dense projections, a five-token speculative draft and the INT4 draft shortlist. The lab accepts up to 10,240 input tokens and 1,024 completion tokens. Reduce **Previous turns with images** if a long conversation hits the input limit.

## Start the private engine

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
export RT_LAB_PORT=8123 RT_BENCH_MODEL=Qwen/Qwen4-35B-A3B RT_QWEN_EFFORT=none
nohup bash -ec '
  python -u lab/qwen4/probe.py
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
