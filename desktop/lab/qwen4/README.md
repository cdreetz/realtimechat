# Voice Lab on the custom Qwen4 H200 engine

Choose **H200 · Qwen4-35B-A3B-FP8** in the browser. Leave **Sampling → Reasoning effort** off for the fastest response. A saved A/B preset can turn it back on. In testing, low effort sometimes used the entire reply budget before producing a tool call. The other sampling controls are disabled because this engine uses greedy decoding.

## What runs on Prime

The unmodified `prime/prime/qwen4-h200:v1` startup service on port 8080 handled text, SSE image requests and WebSocket image requests. Its chat handler skipped assistant turns and tool results, and returned text when asked to call a supplied function. A 200 response from that endpoint alone cannot validate Voice Lab.

The lab uses the same checkpoint and Rust/CUDA sources from the image. The private build runs on loopback port 8001. It accepts streaming Chat Completions with a bearer key. Keep both ports private. The browser uses the existing authenticated SSH tunnel to `rt-lab` on port 8123.

- `prompt.rs` encodes the roles, reasoning setting, tool definitions and calls in Qwen4's checkpoint format. Images stay in the original user and tool messages. Only the initial text prefix is cached.
- `multivision.patch` encodes each image independently and scatters its embeddings at the corresponding positions in the same prompt.
- `voice.rs` streams text, timing markers and complete function calls. `tools.rs` requires native call delimiters, parses typed arguments and rejects malformed or truncated calls. The existing lab still owns permissions, input validation, execution and results.
- `attention.patch` uses full causal attention and CUDA graphs beyond 2,051 tokens. The v1 sparse path produced inconsistent results on identical screenshot requests. This changes long-context computation. Equivalence to the sparse checkpoint is unverified.
- The weights are Qwen4-35B-A3B-FP8 with BF16 dense projections, a five-token speculative draft and the INT4 draft shortlist. The lab accepts up to 10,240 input tokens and 1,024 completion tokens. Reduce **Previous turns with images** if a long conversation hits the input limit.

## Start the private engine

Use the v1 image on one H200 with 16 CPU cores, 128 GB RAM and a 200 GB disk. The test sandbox kept the image's original startup service alive alongside the lab copy. Both loaded weights on the same H200, leaving about 6.6 GiB free with speech loaded. Do not also start vLLM. Check available memory before changing context sizes.

On Prime, wait for the stock checkpoint download and `/health` on port 8080. Install Rust, the CUDA 12.8 development toolkit including nvcc, a C++ toolchain, patch and Python 3. The tested Rust version was 1.100.1. From the remote `desktop` directory run the following.

```sh
umask 077
nohup bash lab/qwen4/serve.sh </dev/null >/tmp/qwen4-lab.log 2>&1 &
echo $! >/tmp/qwen4-lab.pid
```

The script patches a fresh copy of `/opt/qwen4-h200`. Use `--build-only` to run the build and unit tests without starting another instance. Check readiness with `curl -fsS http://127.0.0.1:8001/health`. The expected profile has `fp8_dense=false` and `spec_k=5`.

Use the existing [Voice Lab startup instructions](../README.md#running-on-prime) for the CUDA speech gateway on 9041, `rt-lab` and the Mac launcher. Skip the vLLM command. Export `RT_QWEN_ENGINE=qwen4-h200` for `rt-lab` and use the same `~/.rt-qwen-key` as the engine. Switching the picker to OpenAI leaves ASR and TTS on Prime.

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
  python -u lab/live_controls_check.py
  RT_CLICK_TYPE=1 python -u lab/live_controls_check.py
  python -u lab/chat_check.py
' </dev/null >/tmp/qwen4-lab-check.log 2>&1 &
```

The December 22 H200 run passed all five lab scenarios. In one spoken Save-button test the browser estimated 770 ms to simulated click acknowledgement. The server recorded 352 ms for end detection, 130 ms for final ASR, 1 ms to submit the request with the screen, 235 ms for the complete tool call, and 9 ms for the simulated input round trip. These timings exclude the Mac network path and actual desktop response. The engine reported 400.6 decode tokens/s on one 239-token story. Throughput varies by prompt and draft acceptance.
