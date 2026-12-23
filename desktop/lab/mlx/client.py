"""Temporary Apple Silicon session. The menu owns MLX, Rust, and the helper pipes."""
import asyncio
from contextlib import asynccontextmanager, ExitStack
import os
from pathlib import Path
import runpy
import secrets
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab/mlx"))
from speech import gateway

bridge = runpy.run_path(str(ROOT / "lab/connect.py"))


@asynccontextmanager
async def client(key, binary, port=0):
    if not key or any(c.isspace() for c in key):
        raise ValueError("OpenAI chat key missing")
    browser, worker = secrets.token_hex(32), secrets.token_hex(32)
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    async with gateway(Path(sys.prefix) / "models", worker) as (speech_port, speech, run):
        env = {k: os.environ[k] for k in ("HOME", "PATH", "TMPDIR", "LANG") if k in os.environ}
        env.update(RT_LAB_PYTHON=sys.executable, RT_GATEWAY_TOKEN=worker, RT_LAB_TOKEN=browser,
                   RT_LAB_PORT=str(port), RT_LAB_MLX_PORT=str(speech_port), OPENAI_API_KEY_RT=key)
        pipe = asyncio.subprocess.PIPE
        rust = await asyncio.create_subprocess_exec(str(binary), env=env, cwd=ROOT, stdin=pipe, stdout=pipe)
        try:
            ready = await asyncio.wait_for(rust.stdout.readline(), 8)
            if not ready.startswith(b"MLX_READY "):
                raise RuntimeError("Local Voice Lab failed to bind")
            yield rust, int(ready.split()[1]), browser, speech, run
        finally:
            rust.stdin.close()
            try:
                await asyncio.wait_for(rust.wait(), 3)
            except TimeoutError:
                rust.kill()
                await rust.wait()


async def launch():
    key = os.environ.pop("OPENAI_API_KEY_RT", "")
    with ExitStack() as cleanup:
        # Reuse the signed controls, pointer and revoke path. No new permissions.
        reader, writer = os.pipe()
        cleanup.callback(os.close, reader)
        cleanup.callback(os.close, writer)
        panel = bridge["PanelReceipts"]()
        closed = bridge["menu_events"](sys.stdin.buffer.raw, writer, panel)
        loop = asyncio.get_running_loop()
        commands = asyncio.Queue()

        def receive():
            commands.put_nowait(os.read(reader, 1))

        loop.add_reader(reader, receive)
        cleanup.callback(loop.remove_reader, reader)
        async with client(key, ROOT / "rt-lab", bridge["local_port"](48124)) as (rust, port, token, _, _):
            if closed.is_set():
                return
            url = f"http://127.0.0.1:{port}/#{token}".encode() + bridge["pointer"](cleanup, port, panel)

            def show():
                bridge["browser"](url)
                print("READY", port, flush=True)

            async def tabs():
                while line := await rust.stdout.readline():
                    commands.put_nowait(line.strip())
                commands.put_nowait(b"Q")

            monitor = asyncio.create_task(tabs())
            try:
                show()
                count = 0
                wait = 90
                while True:
                    try:
                        command = await asyncio.wait_for(commands.get(), wait)
                    except TimeoutError:
                        return  # Release weights after the last tab closes.
                    if command == b"R":
                        show()
                        wait = None if count else 90
                    elif command == b"MLX_OPEN":
                        count += 1
                        wait = None
                    elif command == b"MLX_CLOSE":
                        count = max(0, count - 1)
                        wait = None if count else 15
                    else:
                        return
            finally:
                monitor.cancel()


if __name__ == "__main__":
    asyncio.run(launch())
