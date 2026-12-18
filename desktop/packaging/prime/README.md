# Linux inference bundle

Use the [gateway deployment guide](../../crates/gateway/README.md#start-from-the-h200-archive) for prerequisites, digest verification, first installation and the Mac tunnel. The archive targets an isolated Linux x86-64 CUDA 12 H200 host. Only the gateway on loopback port 9041 should be forwarded.

## Reproduce a speech error during image inference

Use the [overlap test](../../tests/vision_overlap.py) on an isolated private vision gateway with the test dependencies installed. Piper can produce different audio for the same sentence. Capture the test's synthetic audio before running the competing requests so a failed recognition can be repeated. Run from the desktop source directory with a new private directory on the Linux server.

```sh
fixtures=$(mktemp -d)
python -IB tests/vision_overlap.py --capture-seed "$fixtures/voice.seed" --repeats 3
# Set DIGEST to pcm_sha256 from the preceding report.
python -IB tests/vision_overlap.py --load-seed "$fixtures/voice.seed" --seed-sha256 "$DIGEST" --repeats 3
```

Pin the digest of the PCM payload. The tagged file has its own, different digest. Only use this test's synthetic files. A replay reuses the recorded input while the separate synthesis request runs normally. Reports count substitutions, omissions, insertions and repetitions without saving the response text. Repeats measure consistency for one recording. Count distinct recordings separately to evaluate recognition across voices or renderings.

To test whether the recognizer depends on alignment within a 20 ms audio frame, use the same tagged seed on an idle private GPU after startup.

```sh
python -IB tests/recognition_phase.py --load-seed "$fixtures/voice.seed" --seed-sha256 "$DIGEST"
```

The test runs four shifts in forward and reverse order on each of two clips. One clip is the stored sample. The second is a fresh synthesis of the same sentence. Each shift transfers only added silence from the end to the beginning, keeping all original samples and the frame count fixed. Compare every final and keep the original zero-offset result. The exit code reports test completion. Inspect `asr_match` for recognition success.

## Select a profile

For a fresh sandbox, pass `--private-vision` to `packaging/macos/provision.py` to add a separate image model. The default provision command keeps text chat, workers and speech. For a manual launch, set `RT_PRIVATE_VISION=1` on the verified `bootstrap.sh` process. Use a clean shell with no custom paths, upstream overrides or hosted planner settings. Direct `serve.sh` launches cannot enable the private vision profile.

On an already provisioned host, stop the previous supervisor first. From the verified extracted bundle directory, the following command starts the private vision profile and reuses the existing speech environment, verified weights, task store and gateway credential.

```bash
umask 077
RT_PRIVATE_VISION=1 nohup packaging/prime/bootstrap.sh \
  >>"$HOME/rt-start.log" 2>&1 </dev/null &
echo $! >"$HOME/rt-start.pid"
```

The extra Qwen3-VL model and F16 projector stay in `$HOME/rt/models`. Omit the environment variable on the next launch to return to text-only mode. Cached model files remain on disk. The `RT_WHISPER_VARIANT` setting independently selects `small.en` (default) or `base.en`.

## Check readiness and recovery

On a fresh host, [bootstrap](bootstrap.sh) installs the CUDA voice runtime while it downloads and verifies the requested weights. Both operations run in separate process groups. A failure or cancellation stops the other group. The installer rolls back only its newly reserved, unverified voice directory. A verified cache remains available on retry. The launcher keeps the runtime lock through installation and the switch to the supervisor.

The [model installer](models.sh) checks cached files against the pinned SHA-256 digests before downloading anything. The packaged [range downloader](transfer.py) shares eight curl workers across the missing files. Each request fetches at most 16 MiB over HTTPS. It must return HTTP 206, the requested byte range and the pinned total size. A failed range gets up to two retries within a five-minute batch deadline. A standalone `models.sh` invocation can select the same path with `RT_MODEL_RANGES=1`. Without that flag it uses the original three concurrent whole-file transfers.

Up to three verifier threads hash completed files while downloads continue. A failed digest cancels outstanding transfers. Publication requires a successful exit, a matching digest for every file and unchanged file identities. An invalid cache entry stops setup. The private log reports transfer time, how many checks finished before the downloader exited and the remaining verification time. These intervals exclude cache checks and publication. Network rates vary between hosts.

Run `python3 -IB tests/test_transfer.py` and `python3 -IB tests/test_bootstrap.py` from `desktop/` on Linux for offline checks of range assembly, retries, verification, cancellation and cache safety.

The private startup log reports the completion time of each operation from their common start. The slower operation determines when the supervisor can start. These times exclude assigning the GPU, uploading the archive, installing system packages and starting the models. Use the authenticated health check to measure readiness. [H200 measurements](../../docs/validation.md#build-33-mac-launch-and-private-inference)

Check the authenticated profile and run the [synthetic acceptance check](../../crates/gateway/README.md#verification) before sharing a screen image. With private vision enabled the client uses `qwen`, and the expected profile is `prime-vision-small-en-v1` or `prime-vision-base-en-v1`. The gateway alone selects `qwen-vision`. The [image policy](../../crates/gateway/README.md#private-screenshot-model) explains approvals, input limits and prompt cache settings.

| Symptom | Check |
| --- | --- |
| Bootstrap exits before launching | Read the role or configuration error in the private log. Check the release digest, free disk, CUDA drivers and file ownership. Another supervisor may already own the runtime lock. |
| Authenticated health returns 503 | Check whether the configured model processes are still loading. Health requires all configured aliases, including the private image model. |
| Text works but private vision is absent | Verify that the archive supports private vision, the launch opted in and the Mac reports the expected profile. Refresh the connection after changing profiles. |
| An image request returns 400 or 429 | Check the image envelope and profile for 400. Only one private image request can run at once. Wait for it to finish before submitting another after 429. |
| A child exits or stops responding | The supervisor shuts down the process groups and exits with failure. Check the named role and the host before relaunching. Automatic restart requires a separate service manager. |

The [supervisor](supervisor.py) checks local HTTP listeners on 8087 for chat, 8088 for background work, 8089 for private vision and 9041 for the gateway. It probes only roles it launched. A hosted foreground replaces the local chat process and excludes private vision. Model listeners use separate temporary credentials. The unauthenticated gateway probe expects 401 and never calls a hosted provider.

For a planned shutdown, verify that the PID in `$HOME/rt-start.pid` still belongs to this supervisor before sending TERM. Relaunch only after the group has stopped. Previously running tasks become interrupted and require explicit retry. Queued tasks may resume on the same worker route. See [task recovery](../../docs/workers.md). Stopping the service leaves the Prime sandbox allocated.
