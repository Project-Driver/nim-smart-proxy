"""nim-smart-proxy v3.

localhost OpenAI-compatible proxy in front of NVIDIA NIM and Ollama, with
per-model pacing inside a shared rolling-60-second total budget and
self-healing failover.

Public API:
    nim_smart_proxy.server.main
    nim_smart_proxy.proxy.BudgetEngine
    nim_smart_proxy.proxy.ProxyHandler

The NVIDIA key is read at call time and never logged.
"""

__version__ = "3.0.0"

from nim_smart_proxy.server import main

__all__ = ["main", "__version__"]
