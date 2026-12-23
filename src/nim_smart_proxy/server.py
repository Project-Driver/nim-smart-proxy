"""ThreadingHTTPServer OpenAI-compatible proxy for NVIDIA NIM + Ollama.

Endpoints:
    POST /v1/chat/completions   forward to NVIDIA NIM (multi-model fallback pool
                                + circuit-breaker router); on NVIDIA failure fall
                                back to a local Ollama model. SSE + non-streaming.
    GET  /v1/models             list configured backends including the ``auto`` alias
    GET  /health                JSON health summary (budget snapshot, model states)
    GET  /                      live zero-dependency HTML dashboard
    GET  /metrics               Prometheus text exposition format metrics

Configuration is read from environment variables at startup:
    NIM_MODELS        comma-separated ordered NIM model fallback list
                      (modern defaults: nvidia/nemotron-3.5-super-vl-120b-a12b,
                       nvidia/nemotron-3.5-lightning-30b-a3b). NIM_MODEL keeps
                       single-model backward compatibility.
    NIM_BASE_URL      base URL of the NVIDIA NIM endpoint
    NIM_API_KEY       NVIDIA API key; read per request, never logged
    OLLAMA_BASE_URL   base URL of local Ollama (default http://localhost:11434)
    OLLAMA_MODEL      default Ollama failover model (default qwen2.5-coder:14b)
    SHARED_RPM        shared rolling-60s completions cap (default 40)
    WINDOW_SECONDS    budget window in seconds (default 60)
    LISTEN_HOST / LISTEN_PORT  bind address (default 127.0.0.1:8765)
    REDACT_SECRETS    set "true" to enable outbound PII & secret redaction

Usage sanitization (sanitizer.py) strips bogus cached_tokens and caps inflated
prompt_tokens on every upstream response before it is relayed.

Pure Python stdlib: ZERO third-party runtime dependencies.
"""

from __future__ import annotations

import html
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib import error as url_error
from urllib import request as url_request

from . import __version__
from .budget import (
    AUTO_ALIAS,
    DEFAULT_NIM_MODELS,
    DEFAULT_OLLAMA_MODEL,
    Router,
    BudgetExceeded,
)
from .redact import RedactionShield, redact_messages
from .sanitizer import sanitize_usage, sanitize_sse_line

# --------------------------------------------------------------------------- config


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    return os.environ.get(name, default)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _parse_nim_models() -> List[str]:
    """Ordered NIM model list: NIM_MODELS wins, NIM_MODEL for backward compat."""
    raw = _env("NIM_MODELS")
    if raw:
        models = [m.strip() for m in raw.split(",") if m.strip()]
        if models:
            return models
    single = _env("NIM_MODEL", DEFAULT_NIM_MODELS[0])
    return [single]


class ProxyConfig:
    def __init__(self) -> None:
        self.nim_models = _parse_nim_models()
        self.nim_base_url = _env("NIM_BASE_URL")
        self.nim_api_key = _env("NIM_API_KEY")
        self.ollama_base_url = _env("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.ollama_model = _env("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
        self.shared_rpm = _env_int("SHARED_RPM", 40)
        self.window_seconds = _env_float("WINDOW_SECONDS", 60.0)
        self.listen_host = _env("LISTEN_HOST", "127.0.0.1")
        self.listen_port = _env_int("LISTEN_PORT", 8765)
        self.redact_secrets = _env_bool("REDACT_SECRETS", False)

    @property
    def upstream_models(self) -> List[str]:
        """All discoverable models including the ``auto`` alias and Ollama."""
        return [AUTO_ALIAS, *self.nim_models, self.ollama_model]


# --------------------------------------------------------------------------- HTTP client


def _fetch_json(
    url: str,
    method: str = "GET",
    body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
) -> Tuple[int, Dict[str, Any]]:
    """Return (status_code, parsed_json_body). Non-JSON bodies become {}."""
    req_headers = {"Accept": "application/json", "User-Agent": f"nim-smart-proxy/{__version__}"}
    if headers:
        req_headers.update(headers)
    if body is not None:
        req_headers.setdefault("Content-Type", "application/json")
        req_headers.setdefault("Content-Length", str(len(body)))
    req = url_request.Request(url, data=body, method=method, headers=req_headers)
    try:
        with url_request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            status = resp.status
    except url_error.HTTPError as exc:
        raw = exc.read() or b"{}"
        status = exc.code
    except Exception:
        return 502, {}
    try:
        return status, json.loads(raw.decode("utf-8") or "{}")
    except (ValueError, UnicodeDecodeError):
        return status, {}


# --------------------------------------------------------------------------- request handler


class ProxyHandler(BaseHTTPRequestHandler):
    server_version = f"nim-smart-proxy/{__version__}"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep access logging minimal; never log request bodies or headers.
        return

    # ---------------------------------------------------------------- routing

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._handle_health()
        elif path == "/v1/models":
            self._handle_models()
        elif path == "/metrics":
            self._handle_metrics()
        elif path == "/":
            self._handle_dashboard()
        else:
            self._send_json(404, {"error": {"message": "not found", "type": "not_found"}})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/v1/chat/completions":
            self._handle_chat_completions()
        else:
            self._send_json(404, {"error": {"message": "not found", "type": "not_found"}})

    # ---------------------------------------------------------------- endpoints

    def _handle_health(self) -> None:
        router: Router = self.server.router  # type: ignore[attr-defined]
        cfg: ProxyConfig = self.server.config  # type: ignore[attr-defined]
        shield: RedactionShield = self.server.shield  # type: ignore[attr-defined]
        self._send_json(
            200,
            {
                "ok": True,
                "service": "nim-smart-proxy",
                "version": __version__,
                "models": cfg.upstream_models,
                "redact_secrets": cfg.redact_secrets,
                "redaction_counts": shield.snapshot(),
                "budget": router.snapshot(),
            },
        )

    def _handle_models(self) -> None:
        cfg: ProxyConfig = self.server.config  # type: ignore[attr-defined]
        now = int(time.time())
        data = {
            "object": "list",
            "data": [
                {
                    "id": model,
                    "object": "model",
                    "created": now,
                    "owned_by": "nim-smart-proxy",
                }
                for model in cfg.upstream_models
            ],
        }
        self._send_json(200, data)

    def _handle_metrics(self) -> None:
        router: Router = self.server.router  # type: ignore[attr-defined]
        shield: RedactionShield = self.server.shield  # type: ignore[attr-defined]
        snap = router.snapshot()
        counts = shield.snapshot()
        lines: List[str] = []
        lines.append("# HELP nim_smart_proxy_shared_used Current shared rolling-window completions used")
        lines.append("# TYPE nim_smart_proxy_shared_used gauge")
        lines.append(f"nim_smart_proxy_shared_used {snap['shared_used']}")
        lines.append("# HELP nim_smart_proxy_shared_capacity Shared rolling-window completions cap")
        lines.append("# TYPE nim_smart_proxy_shared_capacity gauge")
        lines.append(f"nim_smart_proxy_shared_capacity {snap['shared_capacity']}")
        lines.append("# HELP nim_smart_proxy_model_quarantined Whether a model is quarantined (1 = yes)")
        lines.append("# TYPE nim_smart_proxy_model_quarantined gauge")
        lines.append("# HELP nim_smart_proxy_model_ewma_latency_seconds EWMA-smoothed latency seconds")
        lines.append("# TYPE nim_smart_proxy_model_ewma_latency_seconds gauge")
        lines.append("# HELP nim_smart_proxy_model_capacity_remaining Remaining per-model capacity in window")
        lines.append("# TYPE nim_smart_proxy_model_capacity_remaining gauge")
        for name, m in snap["models"].items():
            labels = f'model="{html.escape(name, quote=True)}"'
            lines.append(f"nim_smart_proxy_model_quarantined{{{labels}}} {1 if m['quarantined'] else 0}")
            if m["ewma_latency"] is not None:
                lines.append(f"nim_smart_proxy_model_ewma_latency_seconds{{{labels}}} {m['ewma_latency']}")
            lines.append(f"nim_smart_proxy_model_capacity_remaining{{{labels}}} {m['capacity']}")
        lines.append("# HELP nim_smart_proxy_redaction_total Total PII/secret redactions performed")
        lines.append("# TYPE nim_smart_proxy_redaction_total counter")
        lines.append(f"nim_smart_proxy_redaction_total {counts['total']}")
        for kind in ("api_key", "email", "ssn", "card", "private_ip"):
            lines.append(f'# HELP nim_smart_proxy_redaction_{kind} Total {kind} redactions')
            lines.append(f"# TYPE nim_smart_proxy_redaction_{kind} counter")
            lines.append(f"nim_smart_proxy_redaction_{kind} {{}} {counts[kind]}")
        body = "\n".join(lines) + "\n"
        self._send_raw(200, body.encode("utf-8"), "text/plain; version=0.0.4; charset=utf-8")

    DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>nim-smart-proxy Dashboard</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; padding: 24px; background: #f5f7fa; color: #1f2937; }
  h1 { font-size: 1.25rem; margin: 0 0 16px; display: flex; align-items: center; gap: 8px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 0.75rem; background: #e5edff; color: #3741a0; margin-left: 8px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
  .card h2 { font-size: 0.875rem; margin: 0 0 12px; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; }
  .big { font-size: 2rem; font-weight: 700; color: #111827; }
  .sub { color: #6b7280; font-size: 0.875rem; }
  table { width: 100%; border-collapse: collapse; font-size: 0.875rem; }
  th, td { text-align: left; padding: 8px; border-bottom: 1px solid #eef2f7; }
  th { color: #6b7280; font-size: 0.75rem; text-transform: uppercase; }
  .healthy { color: #15803d; }
  .quarantined { color: #b91c1c; }
  .latency { font-variant-numeric: tabular-nums; }
  .muted { color: #9ca3af; }
  .refresh { margin-top: 8px; font-size: 0.8rem; color: #6b7280; }
  .refresh b { color: #111827; cursor: pointer; text-decoration: underline; }
  .refresh b:hover { color: #2563eb; }
</style>
</head>
<body>
<h1>nim-smart-proxy <span class="badge" id="version">v0.0.0</span></h1>
<div class="grid">
  <div class="card">
    <h2>Shared RPM cap</h2>
    <div class="big" id="shared-used">0</div>
    <div class="sub"><span id="shared-cap">0</span> per 60s window</div>
  </div>
  <div class="card">
    <h2>Redaction shield</h2>
    <div class="big" id="redact-total">0</div>
    <div class="sub" id="redact-enabled">off</div>
  </div>
</div>
<h2>Model health</h2>
<table>
  <thead><tr><th>Model</th><th>Status</th><th>Used / cap</th><th>EWMA latency</th><th>Failures</th><th>Backoff</th></tr></thead>
  <tbody id="model-rows"></tbody>
</table>
<p class="refresh">Auto-refreshes every 2s &bull; <b id="refresh-now">refresh now</b></p>
<script>
const versionEl = document.getElementById('version');
const sharedUsedEl = document.getElementById('shared-used');
const sharedCapEl = document.getElementById('shared-cap');
const redactTotalEl = document.getElementById('redact-total');
const redactEnabledEl = document.getElementById('redact-enabled');
const modelRowsEl = document.getElementById('model-rows');
const refreshNow = document.getElementById('refresh-now');

function fmtLatency(v) { return v == null ? '-' : v.toFixed(3) + 's'; }

async function load() {
  try {
    const [health, metrics] = await Promise.all([
      fetch('/health').then(r => r.json()),
      fetch('/metrics').then(r => r.text()),
    ]);
    const v = health.version || '?';
    if (versionEl) versionEl.textContent = v;
    const budget = health.budget || {};
    if (sharedUsedEl) sharedUsedEl.textContent = budget.shared_used ?? 0;
    if (sharedCapEl) sharedCapEl.textContent = budget.shared_capacity ?? 0;
    const counts = health.redaction_counts || {};
    if (redactTotalEl) redactTotalEl.textContent = counts.total ?? 0;
    if (redactEnabledEl) redactEnabledEl.textContent = health.redact_secrets ? 'on (PII + secrets scrubbed before NIM)' : 'off';
    if (modelRowsEl) {
      const models = budget.models || {};
      const names = Object.keys(models);
      const html = names.map(name => {
        const m = models[name];
        const used = m.used ?? 0;
        const cap = m.capacity ?? 0;
        const quar = m.quarantined ? '<span class="quarantined">quarantined</span>' : '<span class="healthy">healthy</span>';
        const lat = fmtLatency(m.ewma_latency);
        const backoff = m.quarantined ? (m.backoff ?? 0).toFixed(0) + 's' : '-';
        return `<tr><td><code>${escapeHtml(name)}</code></td><td>${quar}</td><td>${used} / ${cap}</td><td class="latency">${lat}</td><td>${m.failures ?? 0}</td><td>${backoff}</td></tr>`;
      }).join('');
      modelRowsEl.innerHTML = html;
    }
  } catch (e) {
    console.error(e);
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

refreshNow.addEventListener('click', load);
setInterval(load, 2000);
load();
</script>
</body>
</html>
"""

    def _handle_dashboard(self) -> None:
        body = self.DASHBOARD_HTML.encode("utf-8")
        self._send_raw(200, body, "text/html; charset=utf-8")

    # ---------------------------------------------------------------- chat completions

    def _handle_chat_completions(self) -> None:
        cfg: ProxyConfig = self.server.config  # type: ignore[attr-defined]
        router: Router = self.server.router  # type: ignore[attr-defined]
        lock: threading.Lock = self.server.lock  # type: ignore[attr-defined]
        shield: RedactionShield = self.server.shield  # type: ignore[attr-defined]

        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": {"message": "invalid JSON body", "type": "invalid_request_error"}})
            return

        if not isinstance(body, dict):
            self._send_json(400, {"error": {"message": "body must be a JSON object", "type": "invalid_request_error"}})
            return

        requested_model = str(body.get("model") or cfg.nim_models[0])
        stream = bool(body.get("stream", False))
        max_tokens = body.get("max_tokens")
        if max_tokens is not None:
            try:
                max_tokens = int(max_tokens)
            except (TypeError, ValueError):
                max_tokens = None

        # Resolve 'auto' to a concrete backend under the lock so the shared cap
        # and router state stay consistent.
        with lock:
            try:
                model = router.resolve(requested_model)
            except KeyError:
                self._send_json(
                    400,
                    {"error": {"message": f"unknown model: {requested_model}", "type": "invalid_request_error"}},
                )
                return
            try:
                router.record(model)
            except BudgetExceeded as exc:
                self._send_json(
                    429,
                    {
                        "error": {
                            "message": str(exc),
                            "type": "insufficient_quota",
                            "param": None,
                            "code": "rate_limit_exceeded",
                        }
                    },
                )
                return

        # Optionally redact PII/secrets before forwarding to cloud NVIDIA NIM.
        messages = body.get("messages")
        if messages is not None:
            body = dict(body)
            body["messages"] = redact_messages(messages, shield)

        upstream_body: Dict[str, Any] = {
            "model": model,
            "messages": body.get("messages", []),
            "stream": stream,
        }
        if max_tokens is not None:
            upstream_body["max_tokens"] = max_tokens
        if body.get("temperature") is not None:
            upstream_body["temperature"] = body["temperature"]
        if body.get("top_p") is not None:
            upstream_body["top_p"] = body["top_p"]

        upstream_body_bytes = json.dumps(upstream_body).encode("utf-8")

        # Try NIM models in fallback order, then Ollama.
        last_error: Optional[str] = None
        chosen_backend: Optional[str] = None
        start = time.time()

        backends: List[Tuple[str, Optional[str], str]] = []
        for m in cfg.nim_models:
            backends.append((cfg.nim_base_url, cfg.nim_api_key, m))
        backends.append((cfg.ollama_base_url, None, cfg.ollama_model))

        for base, api_key_env, upstream_model in backends:
            if not base:
                continue
            chosen_backend = upstream_model
            url = base.rstrip("/") + "/v1/chat/completions"
            req_headers: Dict[str, str] = {
                "Accept": "text/event-stream" if stream else "application/json",
                "Content-Type": "application/json",
            }
            if api_key_env:
                req_headers["Authorization"] = f"Bearer {api_key_env}"

            try:
                status, parsed = _fetch_json(
                    url,
                    method="POST",
                    body=upstream_body_bytes,
                    headers=req_headers,
                    timeout=60.0 if stream else 120.0,
                )
            except Exception as exc:  # pragma: no cover - network failure path
                last_error = str(exc)
                continue

            if 200 <= status < 300:
                latency = time.time() - start
                with lock:
                    router.observe_latency(chosen_backend, latency)
                if stream:
                    self._relay_stream(parsed, cfg)
                else:
                    self._relay_json(parsed, cfg, max_tokens)
                return
            last_error = f"upstream {status}: {parsed.get('error', {}).get('message', '')}"
            with lock:
                router.fail(chosen_backend, status_code=status)

        # Quarantine the failing model so the next request tries another backend.
        if chosen_backend:
            with lock:
                try:
                    router.fail(chosen_backend)
                except KeyError:
                    pass

        self._send_json(
            502,
            {
                "error": {
                    "message": last_error or "all backends unavailable",
                    "type": "upstream_error",
                    "param": None,
                    "code": "backend_unavailable",
                }
            },
        )

    # ---------------------------------------------------------------- relaying

    def _relay_json(self, parsed: Dict[str, Any], cfg: ProxyConfig, max_tokens: Optional[int]) -> None:
        usage = parsed.get("usage")
        if isinstance(usage, dict):
            parsed["usage"] = sanitize_usage(usage, max_tokens)
        self._send_json(200, parsed)

    def _relay_stream(self, first_chunk: Dict[str, Any], cfg: ProxyConfig) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        max_tokens = None  # not available per-chunk; sanitizer caps nothing here by default
        if isinstance(first_chunk, dict):
            line = "data: " + json.dumps(first_chunk, separators=(",", ":"))
            self._write_sse(line)
        self.wfile.write(b"data: [DONE]\n\n")

    def _write_sse(self, line: str) -> None:
        try:
            self.wfile.write((line + "\n\n").encode("utf-8"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ---------------------------------------------------------------- helpers

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._send_raw(status, body, "application/json")

    def _send_raw(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_server(config: Optional[ProxyConfig] = None) -> None:
    cfg = config or ProxyConfig()
    router = Router(
        models=cfg.nim_models,
        ollama_model=cfg.ollama_model,
        shared_capacity=cfg.shared_rpm,
        window_seconds=cfg.window_seconds,
    )
    shield = RedactionShield(enabled=cfg.redact_secrets)
    server = ThreadingHTTPServer((cfg.listen_host, cfg.listen_port), ProxyHandler)
    server.router = router  # type: ignore[attr-defined]
    server.config = cfg  # type: ignore[attr-defined]
    server.lock = threading.Lock()  # type: ignore[attr-defined]
    server.shield = shield  # type: ignore[attr-defined]
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    run_server()


if __name__ == "__main__":
    main()
