"""The language models: Groq online, or Ollama on this computer."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import groq
import httpx
import ollama
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

# Change these (or set the environment variables) to use other models.
CHAT_MODEL = os.getenv("HEALTHBOT_CHAT_MODEL", "llama3.1:8b")
EMBEDDING_MODEL = os.getenv("HEALTHBOT_EMBED_MODEL", "nomic-embed-text")
# Tried in order. Groq limits each model separately, so the next one takes over when one is full.
GROQ_MODELS = os.getenv(
    "HEALTHBOT_GROQ_MODELS", "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"
).split(",")
GROQ_HELPER = os.getenv("HEALTHBOT_GROQ_HELPER", "openai/gpt-oss-20b")

OLLAMA_ERRORS = (ConnectionError, TimeoutError, httpx.HTTPError, ollama.ResponseError)


class AssistantServiceError(RuntimeError):
    """No model could produce an answer; the message is shown to the user."""


@dataclass
class Status:
    running: bool
    chat_models: list[str] = field(default_factory=list)
    has_embeddings: bool = False


def _same_model(installed: str, wanted: str) -> bool:
    return installed == wanted or installed.removesuffix(":latest") == wanted


def ollama_status() -> Status:
    try:
        names = [m.model for m in ollama.Client(timeout=4).list().models if m.model]
    except OLLAMA_ERRORS:
        return Status(running=False)
    chat = sorted(n for n in names if "embed" not in n and "bge-" not in n and "minilm" not in n)
    return Status(True, chat, any(_same_model(n, EMBEDDING_MODEL) for n in names))


def default_model(chat_models: Sequence[str]) -> str | None:
    """The configured model if installed, else another Llama, else whatever is there."""
    for test in (lambda n: _same_model(n, CHAT_MODEL), lambda n: n.startswith("llama")):
        for name in chat_models:
            if test(name):
                return name
    return chat_models[0] if chat_models else None


def _text(chunks: Any) -> Iterator[str]:
    for chunk in chunks:
        if isinstance(chunk.content, str) and chunk.content:
            yield chunk.content


class OllamaEngine:
    online = False
    budget = 7000     # characters of PDF text per question
    history_chars = 900

    def __init__(self, name: str = CHAT_MODEL) -> None:
        self.name = name

    def _model(self, limit: int) -> ChatOllama:
        return ChatOllama(
            model=self.name, temperature=0.1, num_ctx=6144, num_predict=limit, keep_alive="30m"
        )

    def stream(self, messages: list[Any]) -> Iterator[str]:
        received = False
        try:
            for piece in _text(self._model(1100).stream(messages)):
                received = True
                yield piece
        except OLLAMA_ERRORS as error:
            raise AssistantServiceError(
                f"The local model could not answer ({error}). Check that Ollama is open and "
                "that the model shows up in `ollama list`."
            ) from error
        if not received:
            raise AssistantServiceError("The model returned an empty answer. Please try again.")

    def quick(self, messages: list[Any]) -> str:
        """A short helper call. Returns '' on failure, because answers work without it."""
        try:
            return str(self._model(120).invoke(messages).content)
        except OLLAMA_ERRORS:
            return ""


class GroqEngine:
    online = True
    budget = 11000    # keeps a whole request below Groq's free limit of 8,000 tokens a minute
    history_chars = 700

    def __init__(self, key: str) -> None:
        self._key = key

    def _model(self, name: str, limit: int) -> ChatGroq:
        # Thinking uses up the token limit, so keep it short and out of the answer.
        thinking = (
            {"reasoning_effort": "low"} if "gpt-oss" in name else {"reasoning_format": "hidden"}
        )
        return ChatGroq(
            model=name, api_key=self._key, temperature=0.2, max_tokens=limit,
            max_retries=0, timeout=60, **thinking,
        )

    def stream(self, messages: list[Any]) -> Iterator[str]:
        busy = False
        for name in GROQ_MODELS:
            received = False
            try:
                for piece in _text(self._model(name.strip(), 2200).stream(messages)):
                    received = True
                    yield piece
                if received:
                    return
            except (groq.AuthenticationError, groq.PermissionDeniedError) as error:
                raise AssistantServiceError(
                    "Groq did not accept the API key. Check GROQ_API_KEY in the secrets."
                ) from error
            except (groq.APIError, httpx.HTTPError) as error:
                if received:
                    raise AssistantServiceError(
                        "The connection to the online model was lost. Please ask again."
                    ) from error
                busy = busy or isinstance(error, groq.RateLimitError)
        raise AssistantServiceError(
            "The free online limit is used up for now. Wait a minute and ask again. If it keeps "
            "happening, the daily limit has been reached."
            if busy else "The online model could not be reached. Please try again in a moment."
        )

    def quick(self, messages: list[Any]) -> str:
        """A short helper call. Returns '' on failure, because answers work without it."""
        try:
            return str(self._model(GROQ_HELPER, 500).invoke(messages).content)
        except (groq.APIError, httpx.HTTPError):
            return ""
