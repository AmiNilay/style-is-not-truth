"""Minimal client for a free LLM API: Google Gemini or Groq.

Both accept the same OpenAI-style request. Whichever key is set gets used.
"""
import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

PROVIDERS = {
    "GEMINI_API_KEY": (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "gemini-flash-lite-latest",
    ),
    "GROQ_API_KEY": (
        "https://api.groq.com/openai/v1/chat/completions",
        "openai/gpt-oss-120b",
    ),
}


def _provider():
    for name, (url, model) in PROVIDERS.items():
        if os.getenv(name):
            return os.getenv(name), url, os.getenv("LLM_MODEL", model)
    return None


def api_key() -> str | None:
    found = _provider()
    return found[0] if found else None


def model_name() -> str:
    found = _provider()
    return found[2] if found else "no-model"


def ai_name() -> str:
    """The name shown to visitors."""
    return "Groq" if os.getenv("GROQ_API_KEY") and not os.getenv("GEMINI_API_KEY") else "Gemini"


def ask_json(system: str, user: str) -> dict:
    """Send one request and return the parsed JSON reply."""
    found = _provider()
    if not found:
        raise RuntimeError("Set GEMINI_API_KEY or GROQ_API_KEY")
    key, url, model = found
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    for attempt in range(4):
        response = requests.post(url, json=body, timeout=60,
                                 headers={"Authorization": f"Bearer {key}"})
        if response.status_code in (429, 503) and attempt < 3:
            wait = float(response.headers.get("retry-after", 30))
            if wait > 120:
                raise RuntimeError("Daily free limit reached. Try again tomorrow.")
            time.sleep(wait + 1)
            continue
        if not response.ok:
            raise RuntimeError(f"LLM error {response.status_code}: {response.text[:300]}")
        return json.loads(response.json()["choices"][0]["message"]["content"])
