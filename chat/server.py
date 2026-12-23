#!/usr/bin/env python3
"""Minimal zero-dependency SSE web chat server for gemma4-ane (--stdio)."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent


def default_bin() -> str:
    env_bin = os.environ.get("GEMMA4_BIN")
    if env_bin:
        return env_bin
    candidate = REPO / "build" / "gemma4-ane"
    return str(candidate)


def default_model() -> str:
    env_model = os.environ.get("GEMMA4_MODEL")
    if env_model:
        return env_model
    return str(Path("models") / "gemma-4-E2B-it-Q4_0.gguf")


class Engine:
    def __init__(self, binary: str, model: str, backend: str, threads: int, batch: int, ctx: int):
        self.binary = binary
        self.model = model
        self.initial_backend = backend
        self.threads = threads
        self.batch = batch
        self.ctx = ctx
        self.lock = threading.Lock()
        self.proc = None
        self.state = {
            "backend": backend,
            "backend_label": backend,
            "kv_pos": 0,
            "max_ctx": ctx,
        }
        self._start()

    def _start(self):
        cmd = [
            self.binary,
            "--stdio",
            "-m",
            self.model,
            "--backend",
            self.initial_backend,
            "--threads",
            str(self.threads),
            "--batch",
            str(self.batch),
            "--ctx",
            str(self.ctx),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        line = self.proc.stdout.readline()
        if not line:
            code = self.proc.poll()
            raise RuntimeError(f"gemma4-ane exited before ready (code={code})")
        ev = json.loads(line)
        if ev.get("event") != "ready":
            raise RuntimeError(f"Unexpected startup event: {ev}")
        self.state = ev

    def _send(self, payload: dict):
        if not self.proc or self.proc.poll() is not None:
            raise RuntimeError("Silnik gemma4-ane nie działa.")
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def _readline(self) -> dict:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Strumień wyjściowy gemma4-ane został zamknięty.")
        return json.loads(line)

    def status(self) -> dict:
        with self.lock:
            self._send({"cmd": "ping"})
            ev = self._readline()
            if ev.get("event") == "pong":
                self.state["backend"] = ev.get("backend", self.state.get("backend"))
                self.state["kv_pos"] = ev.get("kv_pos", 0)
                self.state["max_ctx"] = ev.get("max_ctx", self.ctx)
            return dict(self.state)

    def reset(self) -> dict:
        with self.lock:
            self._send({"cmd": "reset"})
            ev = self._readline()
            if ev.get("event") == "error":
                raise RuntimeError(ev.get("error", "reset failed"))
            self.state["kv_pos"] = ev.get("kv_pos", 0)
            return dict(self.state)

    def set_backend(self, backend: str) -> dict:
        if backend not in ("cpu", "hybrid", "ane"):
            raise ValueError("Dozwolone backendy: cpu, hybrid, ane.")
        with self.lock:
            self._send({"cmd": "backend", "backend": backend})
            ev = self._readline()
            if ev.get("event") == "error":
                raise RuntimeError(ev.get("error", "backend switch failed"))
            self.state = ev
            return dict(self.state)

    def stream_chat(self, text: str, max_new: int, temp: float, think: bool):
        with self.lock:
            self._send({
                "cmd": "chat",
                "text": text,
                "max_new": max_new,
                "temp": temp,
                "think": think,
            })
            while True:
                ev = self._readline()
                yield ev
                kind = ev.get("event")
                if kind == "done":
                    self.state["kv_pos"] = ev.get("kv_pos", self.state.get("kv_pos", 0))
                    self.state["max_ctx"] = ev.get("max_ctx", self.ctx)
                    self.state["backend"] = ev.get("backend", self.state.get("backend"))
                    break
                if kind == "error":
                    break

    def close(self):
        if self.proc and self.proc.poll() is None:
            try:
                self._send({"cmd": "quit"})
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


def make_handler(engine: Engine, html_bytes: bytes):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[web-chat] {fmt % args}\n")

        def send_json(self, status: int, obj: dict):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Nieprawidłowy rozmiar żądania.")
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self):
            if self.path == "/" or self.path == "/index.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if self.path == "/api/status":
                try:
                    self.send_json(200, engine.status())
                except Exception as exc:
                    self.send_json(503, {"error": str(exc)})
                return
            self.send_error(404)

        def do_POST(self):
            try:
                if self.path == "/api/reset":
                    self.send_json(200, engine.reset())
                    return
                if self.path == "/api/backend":
                    body = self.read_json()
                    st = engine.set_backend(str(body.get("backend", "")).strip())
                    self.send_json(200, st)
                    return
                if self.path == "/api/chat":
                    body = self.read_json()
                    text = str(body.get("text", "")).strip()
                    if not text:
                        raise ValueError("Wiadomość nie może być pusta.")
                    max_new = max(1, min(int(body.get("max_new", 256)), engine.ctx))
                    temp = max(0.0, min(float(body.get("temp", 0.0)), 2.0))
                    think = bool(body.get("think", False))

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    try:
                        for ev in engine.stream_chat(text, max_new, temp, think):
                            chunk = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                self.send_error(404)
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})
            except Exception as exc:
                self.send_json(503, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Gemma 4 E2B local web chat")
    parser.add_argument("--bin", default=default_bin(), help="Path to gemma4-ane binary")
    parser.add_argument("--model", default=default_model(), help="Path to GGUF model")
    parser.add_argument("--backend", default=os.environ.get("GEMMA4_BACKEND", "cpu"),
                        choices=["cpu", "hybrid", "ane"],
                        help="Initial backend (default: cpu, fastest working)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--ctx", type=int, default=2048)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()

    binary = Path(args.bin)
    model = Path(args.model)
    if not binary.exists():
        print(f"Brak binarki {binary}. Zbuduj projekt przez: make -j4", file=sys.stderr)
        return 1
    if not model.exists():
        print(f"Brak modelu {model}. Pobierz przez: make download-model (albo podaj --model).", file=sys.stderr)
        return 1

    html_bytes = (ROOT / "index.html").read_bytes()
    engine = Engine(str(binary), str(model), args.backend, args.threads, args.batch, args.ctx)
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, html_bytes))
        print(
            f"Gemma 4 E2B chat ({engine.state.get('backend_label')}) -> http://{args.host}:{args.port}",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nZatrzymano.", file=sys.stderr)
        finally:
            server.server_close()
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
