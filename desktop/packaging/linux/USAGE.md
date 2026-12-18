# Realtime Desktop for Linux

Check `manifest.json` for CPU and shared library requirements. The local speech build requires an x86-64-v3 processor, including AVX2, FMA, BMI2 and F16C. Model weights are separate.

1. Start `./realtime-desktop` and open the private loopback link it prints. Keep this link private.
2. In preview mode try “Open Notes on the left and open Calculator.” Enable streaming while typing to see the first step before you press Enter.
3. For optional local English speech recognition, set `RT_WHISPER_MODEL` to a trusted whisper.cpp GGML model file before launch. For hosted speech and planning, set `OPENAI_API_KEY` in your environment and launch with `--api`. API usage can incur charges. Check the configured endpoints before using private information.
4. Use `--live` only on a desktop you intend to control. It requires X11 with an EWMH window manager. Run `./realtime-desktop --check-host` to check accessibility. See [host support](docs/host.md) for apps and permissions.

For local planning, set both `RT_LLAMA_SERVER` and `RT_GGUF_MODEL` to trusted absolute paths before launching the app. It starts two separate processes for conversation and background tasks. See [local setup and resource requirements](docs/inference.md#let-the-app-run-the-local-models). The model server, weights and optional Piper environment are separate installations.

Press Escape with the panel focused to stop the current interaction. Ctrl+C in the launching terminal exits the application. An action already submitted to the OS may finish. See [voice and keyboard controls](docs/ui.md) and the [project guide](README.md).
