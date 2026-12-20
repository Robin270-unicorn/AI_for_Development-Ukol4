"""Model access for the agents.

Agents talk to a small `Models` interface so tests can swap in a scripted fake.
The real implementation uses langchain-ollama's ChatOllama, which LangSmith
traces as LLM runs (prompt, output, model name, latency, token counts).
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings

T = TypeVar("T", bound=BaseModel)


class Models(Protocol):
    def structured(self, role: str, schema: type[T], system: str, user: str) -> T: ...

    def text(self, role: str, system: str, user: str) -> str: ...


class ModelError(RuntimeError):
    """The model service failed or kept returning unusable output."""


_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)


class OllamaModels:
    def __init__(self, settings: Settings, max_attempts: int = 3):
        self.settings = settings
        self.max_attempts = max_attempts
        self._chats: dict[str, object] = {}

    def _chat(self, role: str):
        if role not in self._chats:
            from langchain_ollama import ChatOllama

            model = self.settings.model_for(role)
            chat = ChatOllama(
                model=model,
                base_url=self.settings.ollama_base_url,
                temperature=self.settings.temperature,
                seed=self.settings.seed,
                num_ctx=self.settings.num_ctx,
                num_gpu=self.settings.num_gpu,
                reasoning=False,
                client_kwargs={"timeout": self.settings.request_timeout_s},
            )
            self._chats[role] = (chat, model)
        return self._chats[role]

    def _config(self, role: str, model: str) -> dict:
        return {
            "run_name": f"{role}_llm",
            "tags": [f"agent:{role}", f"model:{model}"],
            "metadata": {"agent": role, "model": model, "provider": "ollama"},
        }

    def structured(self, role: str, schema: type[T], system: str, user: str) -> T:
        chat, model = self._chat(role)
        runnable = chat.with_structured_output(schema, method="json_schema")
        messages = [("system", system), ("human", user)]
        last_error: Exception | None = None
        for _ in range(self.max_attempts):
            try:
                result = runnable.invoke(messages, config=self._config(role, model))
                if result is None:
                    raise ValueError("model returned no JSON object")
                return result
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                # Feed the validation error back so the model can repair it.
                messages = [
                    ("system", system),
                    ("human", user),
                    (
                        "human",
                        f"Your previous answer was invalid: {str(exc)[:500]}\n"
                        "Return only a JSON object that matches the schema.",
                    ),
                ]
            except Exception as exc:  # connection errors, missing model, timeouts
                raise ModelError(f"{role} model '{model}' failed: {exc}") from exc
        raise ModelError(f"{role} model '{model}' returned invalid JSON: {last_error}")

    def text(self, role: str, system: str, user: str) -> str:
        chat, model = self._chat(role)
        try:
            msg = chat.invoke([("system", system), ("human", user)], config=self._config(role, model))
        except Exception as exc:
            raise ModelError(f"{role} model '{model}' failed: {exc}") from exc
        return _THINK.sub("", str(msg.content)).strip()


def check_ollama(settings: Settings) -> list[str]:
    """Return a list of human-readable problems (empty when ready)."""
    url = settings.ollama_base_url.rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            tags = json.load(resp)
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        return [
            f"Ollama is not reachable at {settings.ollama_base_url} ({exc}). "
            "Start the Ollama app or run `ollama serve`."
        ]
    have = {m.get("name", "") for m in tags.get("models", [])}
    have |= {n.removesuffix(":latest") for n in have}
    needed = sorted(set(settings.models.values()) | {settings.embed_model})
    return [f"Model '{m}' is not pulled. Run: ollama pull {m}" for m in needed if m not in have]
