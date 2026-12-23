# Voice Lab with temporary Apple Silicon speech

Whisper large-v3-turbo and Kokoro-82M run locally on Metal through MLX. Silero detects speech on the Mac CPU. The same Rust client manages pauses, partial transcripts, interruptions, tools and timing. Chat starts on the first configured OpenAI model. Text, tool results and any shared images go to OpenAI. Microphone audio stays on the Mac.

On an Apple Silicon Mac with Xcode command line tools, Rust and uv, run the following from `desktop/`.

```sh
bash lab/mlx/setup.sh
target/voice-mlx/bin/python -IB lab/mlx/install.py
```

Setup downloads pinned weights and tests the six voices with synthetic audio. For an optional test with two synthetic spoken requests and real OpenAI responses, set `OPENAI_API_KEY_RT` in your shell and run `target/voice-mlx/bin/python -IBu lab/mlx/check.py --chat`. No screen, microphone or desktop input is attached to that test.

Open `~/Applications/Voice Lab MLX.app` and enter a chat key for this session. To start with the key already in your environment, use the following command.

```sh
"$HOME/Applications/Voice Lab MLX.app/Contents/MacOS/VoiceLabMLX" --open-mlx
```

The chip menu reopens the local tab. Closing the last local tab unloads the models after a 15-second reload grace period. Quit from the chip menu to end the session. The separate Prime launcher and existing signed input helpers stay in place. Desktop control needs the installed Voice Lab Controls helper. Local and Prime tabs use separate browser settings.

The installer only creates a new installation. Its support folder is `~/Library/Application Support/Realtime Voice/MLX`. Keep the uv-managed Python 3.12 runtime installed. The source environment and model downloads are under the ignored `desktop/target/voice-mlx` directory.
