"""Unit tests for nim-smart-proxy budget, sanitizer, redaction, and server.

Run with: python3 -m unittest discover -s tests -v
"""

import json
import unittest
from http.client import HTTPConnection

from nim_smart_proxy.budget import (
    Router,
    BudgetExceeded,
    AUTO_ALIAS,
    DEFAULT_NIM_MODELS,
)
from nim_smart_proxy.redact import RedactionShield, redact_text, redact_messages
from nim_smart_proxy.sanitizer import sanitize_usage, sanitize_sse_line
import nim_smart_proxy.server as server_module


class TestBudgetEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.router = Router(
            models=["model-a", "model-b"],
            ollama_model="ollama-model",
            shared_capacity=10,
            window_seconds=60,
        )

    def test_records_and_tracks_shared_cap(self) -> None:
        fair = self.router._fair_share(self.router._now())  # noqa: SLF001
        for _ in range(fair):
            self.router.record("model-a")
        self.assertEqual(self.router.snapshot()["shared_used"], fair)
        with self.assertRaises(BudgetExceeded):
            self.router.record("model-a")

    def test_per_model_cap(self) -> None:
        router = Router(
            models=["model-a", "model-b"],
            ollama_model="ollama-model",
            shared_capacity=100,
            window_seconds=60,
        )
        fair = router._fair_share(router._now())  # noqa: SLF001
        for _ in range(fair):
            router.record("model-a")
        with self.assertRaises(BudgetExceeded):
            router.record("model-a")

    def test_quarantine_redistributes(self) -> None:
        router = Router(
            models=["model-a", "model-b"],
            ollama_model="ollama-model",
            shared_capacity=10,
            window_seconds=60,
        )
        router.fail("model-a", status_code=429)
        router.fail("model-a")
        snap = router.snapshot()
        self.assertTrue(snap["models"]["model-a"]["quarantined"])
        self.assertEqual(snap["models"]["model-b"]["capacity"], 10)

    def test_unknown_model_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.router.record("no-such-model")

    def test_release_ends_quarantine(self) -> None:
        router = Router(
            models=["model-a"],
            ollama_model="ollama-model",
            shared_capacity=10,
            window_seconds=60,
        )
        router.fail("model-a", status_code=429)
        router.fail("model-a")
        router.observe_latency("model-a", 0.1)
        self.assertEqual(router.capacity_for("model-a"), 10)


class TestRouterMultiModel(unittest.TestCase):
    def setUp(self) -> None:
        self.router = Router(
            models=list(DEFAULT_NIM_MODELS),
            ollama_model="qwen2.5-coder:14b",
            shared_capacity=40,
            window_seconds=60,
        )

    def test_auto_picks_lowest_latency_healthy(self) -> None:
        self.router.observe_latency("nvidia/nemotron-3.5-super-vl-120b-a12b", 0.8)
        self.router.observe_latency("nvidia/nemotron-3.5-lightning-30b-a3b", 0.2)
        self.assertEqual(
            self.router.pick_auto(),
            "nvidia/nemotron-3.5-lightning-30b-a3b",
        )

    def test_auto_falls_back_to_ollama_when_nim_quarantined(self) -> None:
        for m in DEFAULT_NIM_MODELS:
            self.router.fail(m, status_code=429)
            self.router.fail(m)
        self.assertEqual(self.router.pick_auto(), "qwen2.5-coder:14b")

    def test_resolve_auto(self) -> None:
        self.assertEqual(self.router.resolve(AUTO_ALIAS), self.router.pick_auto())

    def test_resolve_concrete(self) -> None:
        self.assertEqual(
            self.router.resolve("nvidia/nemotron-3.5-lightning-30b-a3b"),
            "nvidia/nemotron-3.5-lightning-30b-a3b",
        )

    def test_shared_cap_enforced_across_models(self) -> None:
        router = Router(
            models=["m1", "m2"],
            ollama_model="ollama",
            shared_capacity=2,
            window_seconds=60,
        )
        router.record("m1")
        router.record("m2")
        with self.assertRaises(BudgetExceeded):
            router.record("m1")


class TestSanitizer(unittest.TestCase):
    def test_strips_cached_tokens(self) -> None:
        usage = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8, "cached_tokens": 999}
        result = sanitize_usage(usage)
        self.assertEqual(result, {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8})
        self.assertNotIn("cached_tokens", result)

    def test_caps_inflated_prompt_tokens(self) -> None:
        usage = {"prompt_tokens": 10000, "completion_tokens": 1, "total_tokens": 10001}
        result = sanitize_usage(usage, max_tokens=100)
        self.assertEqual(result["prompt_tokens"], 164)
        self.assertEqual(result["total_tokens"], 165)

    def test_recomputes_total(self) -> None:
        usage = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 999}
        result = sanitize_usage(usage)
        self.assertEqual(result["total_tokens"], 8)

    def test_missing_keys_default_zero(self) -> None:
        result = sanitize_usage({})
        self.assertEqual(result, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})

    def test_non_dict_returns_zeros(self) -> None:
        self.assertEqual(sanitize_usage(None), {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})

    def test_sanitize_sse_line_passthrough(self) -> None:
        line = 'data: {"id":"cmpl-1","object":"chat.completion.chunk"}'
        self.assertEqual(sanitize_sse_line(line), line)

    def test_sanitize_sse_line_cleans_usage(self) -> None:
        line = (
            'data: {"id":"cmpl-1","usage":'
            '{"prompt_tokens":10000,"completion_tokens":1,"total_tokens":999,"cached_tokens":5}}'
        )
        result = sanitize_sse_line(line, max_tokens=100)
        self.assertNotIn("cached_tokens", result)
        self.assertIn('"prompt_tokens":164', result)
        self.assertIn('"total_tokens":165', result)

    def test_sanitize_sse_line_no_usage_unchanged(self) -> None:
        line = 'data: {"id":"cmpl-1"}'
        self.assertEqual(sanitize_sse_line(line), line)


class TestRedactionShield(unittest.TestCase):
    def test_off_by_default(self) -> None:
        shield = RedactionShield()
        self.assertFalse(shield.enabled)
        self.assertEqual(
            shield.redact("sk-abc1234567890abcdefghij user@example.com"),
            "sk-abc1234567890abcdefghij user@example.com",
        )

    def test_redact_text_always_redacts(self) -> None:
        # The standalone helper redacts regardless of shield state.
        out = redact_text("sk-abc1234567890abcdefghij user@example.com")
        self.assertIn("[REDACTED_API_KEY]", out)
        self.assertIn("[REDACTED_EMAIL]", out)
        self.assertNotIn("sk-", out)
        self.assertNotIn("user@example.com", out)

    def test_on_redacts_secrets(self) -> None:
        shield = RedactionShield(enabled=True)
        text = (
            "sk-abc1234567890abcdefghij and ghp_abcdefghijklmnopqrstuvwxyz0123456789AB and "
            "AKIAIOSFODNN7EXAMPLE and nvapi-xxxxxxxxxxxxxxxxxxxx and "
            "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.xxx.yyy and "
            "user@example.com and 123-45-6789 and 4111-1111-1111-1111 and 10.0.0.5"
        )
        out = shield.redact(text)
        self.assertIn("[REDACTED_API_KEY]", out)
        self.assertIn("[REDACTED_EMAIL]", out)
        self.assertIn("[REDACTED_SSN]", out)
        self.assertIn("[REDACTED_CARD]", out)
        self.assertIn("[REDACTED_PRIVATE_IP]", out)
        self.assertNotIn("sk-", out)
        self.assertNotIn("user@example.com", out)
        self.assertNotIn("10.0.0.5", out)
        self.assertEqual(shield.stats.api_key, 5)
        self.assertEqual(shield.stats.email, 1)
        self.assertEqual(shield.stats.ssn, 1)
        self.assertEqual(shield.stats.card, 1)
        self.assertEqual(shield.stats.private_ip, 1)

    def test_luhn_rejects_fake_card(self) -> None:
        shield = RedactionShield(enabled=True)
        # 16 digits but fails Luhn -> not redacted
        out = shield.redact("card 1234-5678-9012-3456")
        self.assertEqual(out, "card 1234-5678-9012-3456")
        # valid Luhn card number (4111111111111111) -> redacted
        out = shield.redact("card 4111-1111-1111-1111")
        self.assertIn("[REDACTED_CARD]", out)

    def test_redact_messages(self) -> None:
        shield = RedactionShield(enabled=True)
        messages = [
            {"role": "user", "content": "sk-abc1234567890abcdefghij"},
            {"role": "assistant", "content": "ok"},
        ]
        out = redact_messages(messages, shield)
        self.assertEqual(out[0]["content"], "[REDACTED_API_KEY]")
        self.assertEqual(out[1]["content"], "ok")

    def test_redact_messages_disabled(self) -> None:
        shield = RedactionShield(enabled=False)
        messages = [{"role": "user", "content": "sk-abc1234567890abcdef"}]
        self.assertEqual(redact_messages(messages, shield), messages)


class TestServerEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = server_module.ProxyConfig()
        self.cfg.listen_port = 0  # ephemeral
        self.server = server_module.ThreadingHTTPServer(
            ("127.0.0.1", 0), server_module.ProxyHandler
        )
        self.server.router = Router(
            models=list(DEFAULT_NIM_MODELS),
            ollama_model="qwen2.5-coder:14b",
            shared_capacity=40,
            window_seconds=60,
        )
        self.server.config = self.cfg
        self.server.lock = server_module.threading.Lock()
        self.server.shield = RedactionShield(enabled=False)
        import threading as _t
        self._thread = _t.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self) -> None:
        self.server.shutdown()

    def _get(self, path):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        return resp.status, body

    def test_health(self) -> None:
        status, body = self._get("/health")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertTrue(data["ok"])
        self.assertIn("budget", data)
        self.assertIn("redaction_counts", data)

    def test_models(self) -> None:
        status, body = self._get("/v1/models")
        self.assertEqual(status, 200)
        data = json.loads(body)
        ids = [m["id"] for m in data["data"]]
        self.assertIn(AUTO_ALIAS, ids)
        self.assertIn("qwen2.5-coder:14b", ids)

    def test_metrics(self) -> None:
        status, body = self._get("/metrics")
        self.assertEqual(status, 200)
        text = body.decode("utf-8")
        self.assertIn("nim_smart_proxy_shared_used", text)
        self.assertIn("nim_smart_proxy_redaction_total", text)

    def test_dashboard(self) -> None:
        status, body = self._get("/")
        self.assertEqual(status, 200)
        text = body.decode("utf-8")
        self.assertIn("nim-smart-proxy", text)
        self.assertIn("Shared RPM cap", text)

    def test_chat_completions_rate_limited(self) -> None:
        # Exhaust the shared cap then confirm /health reports it full.
        router = self.server.router
        with self.server.lock:
            cap = self.cfg.shared_rpm
            healthy = len(router._healthy_models(router._now()))  # noqa: SLF001
            fair = cap // healthy
            for _ in range(fair + 1):
                try:
                    router.record("nvidia/nemotron-3.5-lightning-30b-a3b")
                except BudgetExceeded:
                    break
        status, body = self._get("/health")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertGreaterEqual(data["budget"]["shared_used"], fair)


if __name__ == "__main__":
    unittest.main()
