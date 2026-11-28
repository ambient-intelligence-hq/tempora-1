"""OpenAI-compatible client for the API baselines and the label judge.

Any gateway that serves the models works (we used OpenRouter and the Vercel AI Gateway). Configure with
API_BASE_URL (default OpenRouter) and API_KEY; a prefix such as JUDGE_ lets the judge use its own endpoint.
"""
import os

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


def client(prefix: str = "", timeout: float = 900, max_retries: int = 4):
    from openai import OpenAI

    def env(name):
        return (prefix and os.environ.get(f"{prefix}_{name}")) or os.environ.get(name)
    key = env("API_KEY")
    if not key:
        raise SystemExit(f"set API_KEY{f' or {prefix}_API_KEY' if prefix else ''} (see .env.example)")
    return OpenAI(base_url=env("API_BASE_URL") or env("BASE_URL") or DEFAULT_BASE_URL, api_key=key,
                  timeout=timeout, max_retries=max_retries)
