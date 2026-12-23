# nim-smart-proxy

Zero-dependency OpenAI-compatible proxy in front of NVIDIA NIM and Ollama, with
multi-model circuit-breaker failover, outbound PII & secret redaction, usage
sanitization, and a live dashboard.

Pure Python stdlib: ZERO third-party runtime dependencies.

## Standout features (other free NIM proxies do NOT have these)

| Feature | What it does |
|---|---|
| Multi-model fallback pool + circuit-breaker router | Ordered NIM model fallback list (`NIM_MODELS`) with per-model EWMA latency, automatic 429/5xx quarantine + cooldown recovery, and a virtual `auto` alias that picks the lowest-latency healthy NIM model with shared-RPM headroom, failing back cleanly to Ollama. |
| Opt-in outbound PII & secret redaction | Before forwarding to cloud NVIDIA NIM, scrubs API keys (`sk-`, `ghp_`, `github_pat_`, `AKIA`, `nvapi-`, Bearer/JWT), SSNs, credit cards (Luhn-checked), emails, and RFC1918 private IPs with typed placeholders. Enabled via `REDACT_SECRETS=true`. Counts exposed in `/health` and `/metrics`; secret text is never logged. |
| Live zero-dependency dashboard + Prometheus metrics | `GET /` serves a single-file HTML dashboard with a rolling-60s RPM gauge (used / cap), per-model health/quarantine/EWMA latency table, failover count, and redaction counts. `GET /metrics` exports standard Prometheus text exposition format. |

Core endpoints are kept: `POST /v1/chat/completions` (SSE + non-streaming + usage sanitizer fixing bogus `cached_tokens` / inflated `prompt_tokens`), `GET /v1/models`, and `GET /health`.

One shared rolling-60-second completions cap (default 40 RPM) is enforced across every backend.

## What it does

`nim-smart-proxy` exposes `POST /v1/chat/completions` and `GET /v1/models` so any OpenAI SDK client can talk to NVIDIA NIM models through a single local endpoint.

It enforces one shared rolling-60-second completions cap across all backends, rebalances a per-model adaptive quota inside that cap, and fails over from NVIDIA NIM to a local Ollama model when NIM is unavailable. Upstream usage envelopes are sanitized before they reach your client: bogus `cached_tokens` fields are always stripped and inflated `prompt_tokens` values are capped against the request's `max_tokens`.

The proxy never routes to any model other than the backends you configure, and the NVIDIA API key is read per request and never logged.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

Or run with Docker:

```bash
docker build -t nim-smart-proxy .
docker run -p 8765:8765 \
  -e NIM_BASE_URL=https://integrate.api.nvidia.com/v1 \
  -e NIM_API_KEY=your-nvidia-key \
  -e REDACT_SECRETS=true \
  nim-smart-proxy
```

## Drop-in setup

The proxy speaks OpenAI-compatible chat completions, so it works with any OpenAI-based client pointed at `http://127.0.0.1:8765/v1`.

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8765/v1",
    api_key="unused",  # the proxy supplies the NIM key server-side
)

resp = client.chat.completions.create(
    model="auto",  # or a specific model from NIM_MODELS
    messages=[{"role": "user", "content": "Hello"}],
)
print(resp.choices[0].message.content)
```

### LiteLLM

```python
from litellm import completion

resp = completion(
    model="openai/auto",
    api_base="http://127.0.0.1:8765/v1",
    messages=[{"role": "user", "content": "Hello"}],
)
```

### OpenCode / Cline

Set the OpenAI-compatible base URL to `http://127.0.0.1:8765/v1` in your client's model provider settings and use any model name listed by `GET /v1/models` (or `auto`).

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `NIM_MODELS` | `nvidia/nemotron-3.5-super-vl-120b-a12b,nvidia/nemotron-3.5-lightning-30b-a3b` | Comma-separated ordered NIM model fallback list |
| `NIM_MODEL` | (first entry of `NIM_MODELS`) | Single-model backward compatibility |
| `NIM_BASE_URL` | (required) | NVIDIA NIM base URL, e.g. `https://integrate.api.nvidia.com/v1` |
| `NIM_API_KEY` | (required) | NVIDIA API key |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama failover endpoint |
| `OLLAMA_MODEL` | `qwen2.5-coder:14b` | Default Ollama failover model |
| `SHARED_RPM` | `40` | Shared rolling-60s completions cap |
| `WINDOW_SECONDS` | `60` | Budget window in seconds |
| `LISTEN_HOST` | `127.0.0.1` | Bind host |
| `LISTEN_PORT` | `8765` | Bind port |
| `REDACT_SECRETS` | `false` | Set `true` to enable outbound PII & secret redaction |

See `.env.example` for a complete sample.

## Endpoints

### POST /v1/chat/completions

OpenAI-compatible chat completions. `stream: true` is supported and proxied as SSE. The router tries NIM models in fallback order, then Ollama. Upstream usage is sanitized before relay.

### GET /v1/models

Lists the configured backend models, including the `auto` alias and Ollama.

### GET /health

JSON health summary: service version, configured models, redaction flag/counts, and the current budget snapshot (shared used / cap, per-model usage, EWMA latency, quarantine state).

### GET /metrics

Prometheus text exposition format metrics: shared used/cap, per-model quarantine, EWMA latency, remaining capacity, and redaction counters.

### GET /

Live HTML dashboard: rolling-60s RPM gauge (used / cap), per-model health/quarantine/EWMA latency table, failover count, and redaction shield counts. Auto-refreshes every 2 seconds.

## Usage sanitization

Every upstream chat-completions response passes through `sanitizer.sanitize_usage`:

- `cached_tokens` is always removed.
- Any usage key other than `prompt_tokens`, `completion_tokens`, `total_tokens` is dropped.
- `prompt_tokens` above `max_tokens + 64` headroom is capped.
- `total_tokens` is recomputed when inconsistent.

## Redaction shield (`REDACT_SECRETS=true`)

Typed placeholders used (secret text never logged or stored):

- [REDACTED_API_KEY]: sk-, ghp_, github_pat_, AKIA, nvapi-, Bearer/JWT
- [REDACTED_EMAIL]: email addresses
- [REDACTED_SSN]: US social security numbers
- [REDACTED_CARD]: credit cards (Luhn-checked, 13-16 digits)
- [REDACTED_PRIVATE_IP]: RFC1918 private IPv4 addresses

Counts are tracked in memory and surfaced via `/health` (`redaction_counts`) and `/metrics` (`nim_smart_proxy_redaction_*`).

## Comparison vs running raw NIM

| | Raw NVIDIA NIM | nim-smart-proxy |
|---|---|---|
| Models | One at a time | Ordered fallback pool with `auto` alias |
| Failover | Manual | Automatic circuit-breaker to NIM + Ollama |
| Rate limiting | Per-key | Shared 40 RPM rolling cap across all backends |
| Secret protection | None | Opt-in PII & secret redaction before NIM |
| Observability | Upstream only | Live dashboard + Prometheus metrics |
| Usage data | Bogus `cached_tokens` / inflated `prompt_tokens` | Sanitized, consistent usage envelope |
| Dependencies | SDK required | None (pure Python stdlib) |

## Testing

```bash
python3 -m unittest discover -s tests -v
```

CI runs on Python 3.11 and 3.12 via GitHub Actions (`docs/ci-workflow.yml`; the gh OAuth token lacks the `workflow` scope so the template lives under `docs/` rather than `.github/workflows/`).

## License

MIT. See LICENSE.

## Links

- Project home: https://project-driver.com/
- Tools index: https://project-driver.com/tools/
