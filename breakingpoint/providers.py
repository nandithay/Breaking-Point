"""Small REST adapters for two independently hosted models."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Dict, List
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


DEFAULT_MODELS = {"groq": "openai/gpt-oss-20b", "gemini": "gemini-3.8-flash"}
KEY_NAMES = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}


@dataclass
class Reply:
    text: str
    usage: Dict[str, int]
    model: str
    finish_reason: str = ""


class ProviderError(Exception):
    pass


def load_env(path: Path) -> None:
    """Read only simple KEY=value entries without adding a package dependency."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name, value = name.strip(), value.strip()
        if name not in KEY_NAMES.values():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if not os.environ.get(name):
            os.environ[name] = value


def missing_keys(providers: List[str]) -> List[str]:
    return [KEY_NAMES[name] for name in providers if not os.environ.get(KEY_NAMES[name])]


def _post(url: str, headers: Dict[str, str], payload: Dict[str, object]) -> Dict[str, object]:
    request = Request(url, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json",
                               "Accept": "application/json",
                               "User-Agent": "BreakingPointAI/0.1", **headers}, method="POST")
    try:
        with urlopen(request, timeout=90) as response:
            return json.load(response)
    except HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            document = json.loads(body)
            detail = document.get("error", "Request rejected")
            message = detail.get("message", "Request rejected") if isinstance(detail, dict) else str(detail)
        except (ValueError, AttributeError):
            message = " ".join(body.split())[:300] or "Request rejected"
        message = str(message)[:1000]
        for key_name in KEY_NAMES.values():
            secret = os.environ.get(key_name)
            if secret:
                message = message.replace(secret, "[REDACTED]")
        raise ProviderError("HTTP %d: %s" % (exc.code, message)) from None
    except (URLError, TimeoutError) as exc:
        raise ProviderError("Network error: %s" % str(exc.reason if isinstance(exc, URLError) else exc)) from None


def complete(provider: str, model: str, messages: List[Dict[str, str]]) -> Reply:
    if provider == "groq":
        key = os.environ["GROQ_API_KEY"]
        payload = {"model": model, "messages": messages, "temperature": 0,
                   "max_completion_tokens": 3072}
        if model.startswith("openai/gpt-oss-"):
            payload["reasoning_effort"] = "low"
        data = _post(
            "https://api.groq.com/openai/v1/chat/completions",
            {"Authorization": "Bearer " + key},
            payload,
        )
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ProviderError("Groq returned no text candidate") from None
        usage = data.get("usage") or {}
        return Reply(text=text, usage={"input": usage.get("prompt_tokens", 0),
                                         "output": usage.get("completion_tokens", 0)},
                     model=data.get("model", model),
                     finish_reason=data["choices"][0].get("finish_reason") or "")
    if provider == "gemini":
        key = os.environ["GEMINI_API_KEY"]
        contents = [{"role": "model" if message["role"] == "assistant" else "user",
                     "parts": [{"text": message["content"]}]} for message in messages]
        data = _post(
            "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent" % quote(model, safe="-._"),
            {"x-goog-api-key": key},
            {"contents": contents,
             "generationConfig": {"temperature": 0, "maxOutputTokens": 4096}},
        )
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts)
        except (KeyError, IndexError, TypeError):
            raise ProviderError("Gemini returned no text candidate") from None
        usage = data.get("usageMetadata") or {}
        return Reply(text=text, usage={"input": usage.get("promptTokenCount", 0),
                                         "output": usage.get("candidatesTokenCount", 0)},
                     model=data.get("modelVersion", model),
                     finish_reason=data["candidates"][0].get("finishReason") or "")
    raise ValueError("Unknown provider: " + provider)
