# Voice Lab on one H200

This configuration uses the browser lab's Qwen4 model, chat endpoint and
image inputs. The original benchmark fixture retains its three functions
for comparable measurements. The current browser lab offers 13 functions.
The speech service stays separate. Never run a second model on a GPU that
already has a copy loaded.

## Start the server

Use the private Prime sandbox. The script expects the BF16
[Qwen4-35B-A3B checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)
in `~/qwen4`, a vLLM installation in `~/llm` and the same private
`~/.rt-qwen-key` as the lab. Keep the token out of command line arguments.
Run these commands from the remote `desktop` directory.

```sh
umask 077
source "$HOME/llm/bin/activate"
export RT_QWEN_PROFILE=graphs
nohup bash lab/serve_qwen4.sh </dev/null >/tmp/rt-vllm.log 2>&1 &
echo $! >/tmp/rt-vllm.pid
```

Check readiness without sending an inference request.

```sh
curl --max-time 3 -fsS http://127.0.0.1:8001/health
tail -n 12 /tmp/rt-vllm.log
```

Set `RT_QWEN_PROFILE` before launch. A server restart is required to change it.

- `graphs` captures decode-only CUDA graphs for batch sizes 1 and 2. It
  leaves the KV cache at the default precision and disables torch.compile.
- `mtp` uses three draft tokens with a shared index, an NVFP4 KV cache
  and an FP8 indexer cache. This profile uses vLLM's compilation defaults.

The [vLLM serving recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=h200&variant=bf16)
provides the starting point. The launcher binds only to loopback, keeps the
32,768-token context and limits concurrent sequences to two. A 48 GB host
has little room for a 41 GB embedding table alongside the speech service,
so embeddings stay in GPU memory. The active nightly build rejects a forced
Rust frontend for multimodal inputs. This launcher uses the Python HTTP
frontend for images and leaves the Voice Lab server in Rust.

## Measure the chat model separately

Use a fresh sandbox or an otherwise quiet model server. The test reads a
synthetic request fixture captured from a clean Voice Lab session. It sends
only generated inputs, never reads the desktop, and never executes tools.
Pillow and DejaVu Sans render the synthetic 1440 × 900 JPEG.

```sh
umask 077
nohup python -u lab/qwen_bench.py --runs 5 </dev/null >/tmp/qwen-none.log 2>&1 &
```

Once the run has finished, repeat with low reasoning.

```sh
nohup python -u lab/qwen_bench.py --runs 5 --effort low --max-tokens 512 --cases chat screen click \
    </dev/null >/tmp/qwen-low.log 2>&1 &
```

- Each case prints an unscored warm-up at index zero, then one row per
  request and a summary. A nonzero exit means at least one scored request
  failed validation. The summary shows medians over valid requests only.
- `chat` checks a simple sum. `screen` requires a native `view_window` call.
  `click` requires a native click on the synthetic filename. An answer
  claiming that a tool ran fails unless it emitted the expected call.
- `text` asks for a story, capped at 128 tokens for sustained decode testing.
  The other cases use the original lab fixture's 220-token cap and fail on
  truncation. To reproduce the revised browser defaults, use
  `--effort low --max-tokens 512`. Compare both caps at the same effort to
  isolate the effect of truncation. Optional `--seed 42` fixes the sampling
  seed on every request.
- `first_generated_ms` measures time to the first emitted text, reasoning or
  tool delta. `first_delta_ms` excludes reasoning. The parser can buffer some
  tokens before emitting a tool call. `finish_ms` includes the entire streamed
  response through its finish reason. All times start immediately before HTTP.
- `total_tps` includes prefill and all generated tokens. `decode_tps` estimates
  steady-state text throughput using the tokens after the first delta. It
  applies only to text generation with reasoning off. None of these timings
  includes speech detection, transcription, browser capture, network transit
  to the laptop or mouse input.

## MTP measurements on December 22, 2026

The [70 scored requests](../docs/voice-lab-qwen4-mtp.csv) ran directly on
one isolated Prime H200 with 12 CPU cores, 48 GB of host memory, the BF16
checkpoint above, CUDA 12.8.1 and
[vLLM nightly 0.36.0rc1.dev577+ge1f1522a6](https://github.com/vllm-project/vllm/commit/e1f1522a6fc149398ae5ac9067b1d54292342537).
The Voice Lab audio services were absent from this test GPU.
Engine initialization including first-run kernel compilation took 405.81 s.
The server used its Python frontend and reported that the draft model
accepts text while the target verifies tokens with the screenshot available.

The initial suite ran five trials per case. On the three valid long-text
requests, median decode was 277.1 tokens/s and median throughput including
prefill was 215.1 tokens/s. The other two stories produced unsolicited
`click` calls. The benchmark never executed a click. For low reasoning
with a 512-token cap, 5/5 screenshot calls and 3/5 clicks passed.

The separate comparison suite used `--runs 10 --effort low --max-tokens 512
--cases screen click`. All 20 responses finished within the cap. One click
request returned `view_window`, and another aimed below the filename. The
table shows medians for passing trials only.

| Synthetic task | Passed | First visible delta | Response complete |
| --- | ---: | ---: | ---: |
| Request a screenshot | 10/10 | 177 ms | 192 ms |
| Click a filename in a supplied image | 8/10 | 357 ms | 447 ms |

Keep `graphs` as the default. The MTP run was fast, but the missed
targets and unsolicited calls matter for desktop control. These small,
unseeded trials on separate machines and nightly versions cannot establish
whether MTP caused those errors.
