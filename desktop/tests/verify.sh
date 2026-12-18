#!/bin/sh
# Run on a disposable Linux build host. Optional LOCAL_MODEL is a path to
# Whisper tiny.en. Set SPEECH_SAMPLE to override the repository WAV location.
set -eu
# The executable probes below load files directly from this directory.
export CARGO_TARGET_DIR="$PWD/target"
SPEECH_SAMPLE="${SPEECH_SAMPLE:-../sample/female.wav}"
LOCAL_MODEL="${LOCAL_MODEL:-}"
unset RT_PRIME_TEAM_ID RT_LLAMA_SERVER RT_GGUF_MODEL RT_CHAT_MODEL RT_WORKER_MODEL \
      RT_REMOTE_TASKS RT_GATEWAY_STATE_DIR RT_REMOTE_BASE_URL RT_REMOTE_API_KEY RT_REMOTE_MODEL RT_GATEWAY_TOKEN \
      RT_CHAT_BASE_URL RT_CHAT_API_KEY RT_WHISPER_MODEL OPENAI_API_KEY RT_WORKER_API_KEY \
      RT_WORKER_BASE_URL RT_STATE_DIR RT_WARM_PLANNER RT_PIPER_PYTHON RT_PIPER_MODEL \
      RT_ASR_PARTIAL_CONTEXT RT_ASR_TIMING_FILE
if ! python3 -IB -c 'from websockets.sync.client import connect; from websockets.legacy.framing import Frame'; then
    echo 'Use the Python test environment in docs/validation.md under Reproduce.' >&2
    exit 1
fi
cargo fmt --all --check
cargo test --locked --workspace
python3 packaging/linux/test_verify.py
python3 -IB tests/test_bootstrap.py
python3 -IB tests/test_transfer.py
python3 packaging/macos/test_acceptance.py
python3 packaging/macos/test_signing.py
python3 packaging/macos/test_connect.py
python3 packaging/macos/test_provision.py
python3 packaging/macos/test_try_voice.py
python3 -IB packaging/macos/test_install.py
python3 packaging/macos/test_setup_access.py
python3 packaging/macos/test_verified_build.py
python3 packaging/macos/test_check_cpu.py
python3 packaging/macos/test_live_calculator.py
python3 tests/test_continuous_voice.py
python3 tests/test_chrome_voice.py
python3 -IB tests/test_placement_relay.py
python3 -IB tests/test_chrome_layout_relay.py
python3 -IB tests/test_early_chrome_voice.py
python3 -IB tests/test_early_chrome_relay.py
python3 -IB tests/test_asr_cancel_compare.py
python3 -IB tests/test_asr_onset_compare.py
python3 -IB tests/test_chrome_conversation.py
python3 -IB tests/test_two_turn_relay.py
python3 -IB tests/test_forecast_voice.py
python3 -IB tests/test_mac_mail_voice.py
python3 -IB tests/test_placement_onsets.py
python3 -IB tests/test_mac_voice_preview.py
python3 -IB tests/test_mac_calculator_panel.py
python3 -IB tests/test_vision_overlap.py
python3 tests/test_heldout_voice.py
python3 tests/corrected_voice.py --remote --check
python3 tests/test_compare_continuous.py
python3 tests/test_compare_corrections.py
python3 tests/test_compare_quiet.py
python3 tests/test_asr_onsets.py
python3 tests/test_asr_alignment.py
python3 tests/test_asr_first_tokens.py
python3 tests/test_asr_fresh.py
python3 tests/test_remote_stop_timing.py
python3 tests/test_action_timing.py
python3 tests/test_stop_evidence.py
python3 tests/test_stop_confidence.py
python3 tests/test_asr_mid.py
python3 tests/test_pace_context.py
python3 crates/gateway/tests/test_asr_timing.py
python3 tests/test_private_prompt_ab.py
python3 tests/test_isolated_voice.py
python3 tests/test_question_gate.py
python3 tests/score_voice.py --self-test
python3 -I -B tests/hosted_vision.py --self-test
python3 tests/score_voice.py docs/acoustic-replay.jsonl
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked -p rt-host --target aarch64-apple-darwin --all-targets -- -D warnings
cargo bench --locked -p rt-engine --bench dispatch
cargo run --locked -p rt-engine --example vad_replay -- "$SPEECH_SAMPLE"
sh crates/host/tests/xvfb.sh
if [ -n "$LOCAL_MODEL" ]; then
    cargo build --locked -p realtime-desktop --release --features local-asr
    cargo test --locked --release --workspace --exclude rt-gateway --all-features
    # A restored source archive can predate the old executable. Rebuild the
    # gateway even if Cargo considers every tracked source file fresh.
    cargo clean --release -p rt-gateway
    cargo test --locked --release -p rt-gateway --features asr
    cargo test --locked --release -p rt-gateway --features asr-timing --lib
    cargo clippy --locked --release -p rt-gateway --features asr-timing --all-targets -- -D warnings
    cargo build --locked --release -p rt-gateway --features asr
    python3 tests/supervisor.py --cpu-gateway target/release/rt-gateway
    python3 tests/gateway.py target/release/rt-gateway "$LOCAL_MODEL"
    python3 tests/gateway_stall.py target/release/rt-gateway "$LOCAL_MODEL"
    python3 tests/server_tasks.py target/release/rt-gateway "$LOCAL_MODEL"
    cargo clippy --locked --release -p rt-gateway --features asr --all-targets -- -D warnings
    cargo clippy --locked --release --workspace --exclude rt-gateway --all-features --all-targets -- -D warnings
    cargo run --locked --release -p rt-local-asr --features whisper --example replay -- "$LOCAL_MODEL" "$SPEECH_SAMPLE"
    RT_WHISPER_MODEL="$LOCAL_MODEL" sh tests/desktop.sh
    RT_WHISPER_MODEL="$LOCAL_MODEL" sh tests/desktop.sh target/release/realtime-desktop barge-in
else
    cargo build --locked --release -p realtime-desktop
fi
sh tests/desktop.sh
sh tests/controls.sh
sh tests/insert.sh
python3 tests/interruptions.py
# These tests interrupt and suspend their own helper processes. Give each
# harness an independent session and propagate its actual exit status.
setsid --wait python3 tests/launcher_exit.py
setsid --wait python3 tests/controller_timeout.py
python3 tests/launch_scope.py
python3 tests/desktop_awareness.py target/release/realtime-desktop
python3 tests/chrome_layout.py target/release/realtime-desktop
python3 tests/awareness_live.py target/release/realtime-desktop
python3 tests/awareness_live.py target/release/realtime-desktop --corners
python3 tests/awareness_live.py target/release/realtime-desktop --delayed-focus
python3 tests/overlap.py target/release/realtime-desktop
python3 tests/visible_windows.py target/release/realtime-desktop
python3 tests/window_controls.py target/release/realtime-desktop
python3 tests/window_planner.py target/release/realtime-desktop
python3 tests/speech_burst.py
python3 tests/recovery.py
python3 tests/remote.py
python3 tests/test_remote_tasks_preview.py target/release/realtime-desktop
python3 tests/test_remote_pool.py target/release/realtime-desktop
python3 tests/speech_prepare.py target/release/realtime-desktop
python3 tests/speech_recovery.py
python3 tests/managed.py target/release/realtime-desktop
python3 tests/soak.py --turns 200
node --test ui/tests/audio.test.cjs
node ui/tests/mic-restart.cjs
node tests/ui-work.cjs
node tests/ui-server-tasks.cjs
target/release/realtime-desktop >"$HOME/rt-server-$$.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; rm -f "$HOME/rt-server-$$.log"' EXIT
for attempt in $(seq 1 100); do
    if grep -q '^http://' "$HOME/rt-server-$$.log"; then break; fi
    sleep .02
done
node tests/ui.cjs "$(tail -1 "$HOME/rt-server-$$.log")"
