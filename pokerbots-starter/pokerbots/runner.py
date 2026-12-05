"""Engine-side handle on one bot process.

Two backends:

* ``docker`` (event server): every bot is its own container with no
  network, a read-only filesystem, capped memory/CPU/PIDs, no capabilities,
  a non-root user, and the gVisor runtime by default. The only channel to
  the outside is stdin/stdout to this process.
* ``local`` (laptops, tests, ``local_match.py``): a plain subprocess.
  NOT a security boundary. The server refuses it unless
  PB_ALLOW_INSECURE_LOCAL=1.

The engine never trusts what comes back: replies are matched by request id,
lines are length-capped, and anything malformed counts as a failed decision.
"""

from __future__ import annotations

import asyncio
import collections
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path(__file__).resolve().parent / "harness.py"

MAX_LINE = 8192             # bytes per protocol line from a bot
MAX_STDIN_BUFFER = 1 << 20  # if a bot stops reading for this long, kill it
LOG_LIMIT = 64 * 1024       # stderr bytes kept per bot (ring buffer)
LOG_LINE = 2000             # longest single log line kept


@dataclass
class SandboxConfig:
    backend: str = "local"            # "docker" | "local"
    image: str = "pokerbots-bot:latest"
    runtime: str = "runsc"            # gVisor; "" to use docker's default runc
    memory_mb: int = 256
    cpus: float = 0.5
    pids: int = 32
    python: str = sys.executable

    @classmethod
    def from_env(cls) -> "SandboxConfig":
        return cls(
            backend=os.environ.get("PB_BACKEND", "local"),
            image=os.environ.get("PB_BOT_IMAGE", "pokerbots-bot:latest"),
            runtime=os.environ.get("PB_DOCKER_RUNTIME", "runsc"),
            memory_mb=int(os.environ.get("PB_BOT_MEMORY_MB", "256")),
            cpus=float(os.environ.get("PB_BOT_CPUS", "0.5")),
        )


@dataclass
class BotCounters:
    requests: int = 0
    timeouts: int = 0
    invalid: int = 0
    errors: int = 0
    crashes: int = 0
    restarts: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    # coarse histogram for p50/p99 without storing samples
    buckets: list = field(default_factory=lambda: [0] * 12)

    _EDGES = (1, 2, 5, 10, 20, 50, 100, 200, 400, 700, 1000)

    def record(self, ms: float) -> None:
        self.total_ms += ms
        self.max_ms = max(self.max_ms, ms)
        for i, edge in enumerate(self._EDGES):
            if ms <= edge:
                self.buckets[i] += 1
                return
        self.buckets[-1] += 1

    def percentile(self, q: float) -> float:
        n = sum(self.buckets)
        if not n:
            return 0.0
        target = q * n
        acc = 0
        for i, c in enumerate(self.buckets):
            acc += c
            if acc >= target:
                return float(self._EDGES[i]) if i < len(self._EDGES) else 1000.0 + 1
        return 1001.0

    def to_dict(self) -> dict:
        answered = max(1, self.requests - self.timeouts)
        return {
            "requests": self.requests,
            "timeouts": self.timeouts,
            "invalid": self.invalid,
            "errors": self.errors,
            "crashes": self.crashes,
            "restarts": self.restarts,
            "mean_ms": round(self.total_ms / answered, 2),
            "p50_ms": self.percentile(0.5),
            "p99_ms": self.percentile(0.99),
            "max_ms": round(self.max_ms, 1),
        }


class BotProcess:
    """One running bot. Create, `await start()`, then `request()` / `notify()`."""

    def __init__(self, key: str, bot_path: str | Path, config: SandboxConfig | None = None,
                 label: str = ""):
        self.key = key                      # unique per process, e.g. team-version
        self.bot_path = str(Path(bot_path).resolve())
        self.config = config or SandboxConfig()
        self.label = label or key
        self.proc: asyncio.subprocess.Process | None = None
        self.alive = False
        self.counters = BotCounters()
        self.consecutive_failures = 0
        self._log: collections.deque[str] = collections.deque()
        self._log_bytes = 0
        self._log_dropped = 0
        self._next_id = 0
        self._waiting: dict[int, asyncio.Future] = {}
        self._ready: asyncio.Future | None = None
        self._tasks: list[asyncio.Task] = []
        self.container_name: str | None = None
        self.started_at: float | None = None

    # ------------------------------------------------------------- lifecycle
    def _command(self) -> list[str]:
        c = self.config
        if c.backend == "docker":
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in self.key)
            self.container_name = f"pb-{safe}-{int(time.time() * 1000) % 10**8}"
            cmd = [
                "docker", "run", "-i", "--rm",
                "--name", self.container_name,
                "--network", "none",
                "--read-only",
                "--tmpfs", "/tmp:rw,size=16m,noexec,nosuid,nodev",
                "--memory", f"{c.memory_mb}m",
                "--memory-swap", f"{c.memory_mb}m",
                "--cpus", str(c.cpus),
                "--pids-limit", str(c.pids),
                "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges",
                "--user", "65534:65534",
                "--ulimit", "nofile=64:64",
                "--ulimit", "fsize=1048576:1048576",
                # docker also writes container output to disk; cap it so a
                # bot printing gigabytes cannot fill the VM's disk
                "--log-opt", "max-size=1m", "--log-opt", "max-file=1",
                "--env", "PYTHONUNBUFFERED=1",
                "-v", f"{self.bot_path}:/bot/bot.py:ro",
            ]
            if c.runtime:
                cmd += ["--runtime", c.runtime]
            cmd += [c.image, "python", "-I", "/opt/pb/pokerbots/harness.py", "/bot/bot.py"]
            return cmd
        if c.backend == "local":
            return [c.python, "-I", str(HARNESS), self.bot_path]
        raise ValueError(f"unknown backend {c.backend!r}")

    async def start(self, timeout: float = 10.0) -> bool:
        """Launch and wait for the bot to load. False if it failed to start."""
        await self.stop()
        loop = asyncio.get_running_loop()
        self._ready = loop.create_future()
        kwargs = {}
        if self.config.backend == "local":
            kwargs["start_new_session"] = True
            kwargs["cwd"] = str(Path(self.bot_path).parent)
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self._command(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=MAX_LINE,
                **kwargs,
            )
        except (OSError, ValueError) as e:
            self._append_log(f"[engine] could not launch bot: {e}\n")
            return False
        self.started_at = time.monotonic()
        self.consecutive_failures = 0
        self._tasks = [
            asyncio.create_task(self._read_stdout(self.proc)),
            asyncio.create_task(self._read_stderr(self.proc)),
        ]
        try:
            ok = await asyncio.wait_for(asyncio.shield(self._ready), timeout)
        except asyncio.TimeoutError:
            self._append_log(f"[engine] bot did not finish loading within {timeout:.0f}s\n")
            ok = False
        if ok and self.proc is not None and self.proc.returncode is None:
            self.alive = True  # only now do requests get sent
            return True
        await self.stop()
        return False

    async def stop(self) -> None:
        proc, self.proc = self.proc, None
        self.alive = False
        for fut in self._waiting.values():
            if not fut.done():
                fut.set_result(None)
        self._waiting.clear()
        if proc is not None:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            if self.config.backend == "docker" and self.container_name:
                # Killing the docker CLI does not always stop the container.
                try:
                    k = await asyncio.create_subprocess_exec(
                        "docker", "kill", self.container_name,
                        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
                    await asyncio.wait_for(k.wait(), 10)
                except (OSError, asyncio.TimeoutError):
                    pass
            try:
                await asyncio.wait_for(proc.wait(), 5)
            except asyncio.TimeoutError:
                pass
        for t in self._tasks:
            t.cancel()
        self._tasks = []

    # ------------------------------------------------------------------ I/O
    async def _read_stdout(self, proc) -> None:
        reader = proc.stdout
        try:
            while True:
                try:
                    line = await reader.readline()
                except (asyncio.LimitOverrunError, ValueError):
                    self._append_log("[engine] protocol line too long; bot killed\n")
                    self.counters.invalid += 1
                    break
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    self.counters.invalid += 1
                    continue
                if not isinstance(msg, dict):
                    self.counters.invalid += 1
                    continue
                if msg.get("type") == "ready":
                    if self._ready and not self._ready.done():
                        self._ready.set_result(True)
                    continue
                if msg.get("type") == "load_error":
                    if self._ready and not self._ready.done():
                        self._ready.set_result(False)
                    continue
                mid = msg.get("id")
                fut = self._waiting.pop(mid, None) if isinstance(mid, int) else None
                if fut is not None and not fut.done():
                    fut.set_result(msg)
                # replies to requests that already timed out are ignored
        except asyncio.CancelledError:
            return
        finally:
            if self.proc is proc:
                self._on_exit()

    async def _read_stderr(self, proc) -> None:
        reader = proc.stderr
        try:
            while True:
                chunk = await reader.read(4096)
                if not chunk:
                    break
                self._append_log(chunk.decode("utf-8", "replace"))
        except asyncio.CancelledError:
            return
        except Exception:  # noqa: BLE001
            return

    def _append_log(self, text: str) -> None:
        for line in text.splitlines(keepends=True):
            if len(line) > LOG_LINE:
                line = line[:LOG_LINE] + "…\n"
            self._log.append(line)
            self._log_bytes += len(line)
        while self._log_bytes > LOG_LIMIT and self._log:
            self._log_bytes -= len(self._log.popleft())
            self._log_dropped += 1

    def _on_exit(self) -> None:
        if self.alive:
            self.alive = False
            self.counters.crashes += 1
            self._append_log("[engine] bot process exited\n")
        for fut in self._waiting.values():
            if not fut.done():
                fut.set_result(None)
        self._waiting.clear()
        if self._ready and not self._ready.done():
            self._ready.set_result(False)

    def log_tail(self, max_chars: int = LOG_LIMIT) -> str:
        text = "".join(self._log)
        return text[-max_chars:]

    def _write(self, msg: dict) -> bool:
        proc = self.proc
        if not self.alive or proc is None or proc.stdin is None:
            return False
        transport = proc.stdin.transport
        if transport is not None and transport.get_write_buffer_size() > MAX_STDIN_BUFFER:
            self._append_log("[engine] bot stopped reading its input; killed\n")
            asyncio.get_running_loop().create_task(self.stop())
            self.counters.crashes += 1
            return False
        try:
            proc.stdin.write((json.dumps(msg, separators=(",", ":")) + "\n").encode())
        except (BrokenPipeError, ConnectionResetError, RuntimeError):
            return False
        return True

    def notify(self, msg: dict) -> None:
        """Fire-and-forget message (round_start, hand_start, hand_end)."""
        self._write(msg)

    async def request(self, msg: dict, timeout: float) -> tuple[dict | None, float, str]:
        """Send a request and wait for its reply.

        Returns (reply, elapsed_ms, status) where status is one of
        "ok", "timeout", "error" (bot raised), "dead".
        """
        self.counters.requests += 1
        if not self.alive:
            self.consecutive_failures += 1
            return None, 0.0, "dead"
        self._next_id += 1
        rid = self._next_id
        fut = asyncio.get_running_loop().create_future()
        self._waiting[rid] = fut
        t0 = time.perf_counter()
        if not self._write({**msg, "id": rid}):
            self._waiting.pop(rid, None)
            self.consecutive_failures += 1
            return None, 0.0, "dead"
        try:
            reply = await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self._waiting.pop(rid, None)
            self.counters.timeouts += 1
            self.consecutive_failures += 1
            return None, (time.perf_counter() - t0) * 1000, "timeout"
        ms = (time.perf_counter() - t0) * 1000
        if reply is None:
            self.consecutive_failures += 1
            return None, ms, "dead"
        self.counters.record(ms)
        if "error" in reply:
            self.counters.errors += 1
            self.consecutive_failures += 1
            return None, ms, "error"
        self.consecutive_failures = 0
        return reply, ms, "ok"
