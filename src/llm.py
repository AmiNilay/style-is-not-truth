"""Minimal client for Groq's free, OpenAI-compatible API."""
import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()
URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"


def api_key() -> str | None:
    return os.getenv("GROQ_API_KEY")


def ask_json(system: str, user: str, model: str | None = None) -> dict:
    """Send one request and return the parsed JSON reply."""
    key = api_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set")
    body = {
        "model": model or os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    for attempt in range(4):
        response = requests.post(URL, json=body, timeout=60,
                                 headers={"Authorization": f"Bearer {key}"})
        if response.status_code == 429 and attempt < 3:
            wait = float(response.headers.get("retry-after", 20))
            if wait > 120:
                raise RuntimeError("Daily free limit reached. Try again tomorrow.")
            time.sleep(wait + 1)
            continue
        if not response.ok:
            raise RuntimeError(f"Groq error {response.status_code}: {response.text[:300]}")
        return json.loads(response.json()["choices"][0]["message"]["content"])
