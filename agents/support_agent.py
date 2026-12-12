"""Empathetic response generation with local Ollama or a deterministic mock."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class EmotionalSupportAgent:
    """Uses Ollama locally and keeps short conversation context in memory."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 2.0,
        force_mock: bool = False,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen3:4b")
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.mode = "mock"
        self.context: list[dict[str, str]] = []
        if not force_mock and not self._is_kaggle_environment():
            self.refresh_mode()

    @staticmethod
    def _is_kaggle_environment() -> bool:
        """Detect Kaggle kernels so they never probe a presumed local Ollama service."""
        return any(
            os.getenv(name)
            for name in ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_URL_BASE", "KAGGLE_KERNEL_INTEGRATIONS")
        )

    def refresh_mode(self) -> str:
        """Check local Ollama and the requested model without using the network."""
        try:
            with urlopen(f"{self.base_url}/api/tags", timeout=self.timeout) as response:
                models = json.loads(response.read().decode("utf-8")).get("models", [])
            found = any(item.get("name", "").split(":")[0] == self.model.split(":")[0] for item in models)
            self.mode = "local" if found else "mock"
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, AttributeError):
            self.mode = "mock"
        return self.mode

    def respond(
        self,
        message: str,
        mood_context: dict[str, Any] | None = None,
        conversation: list[dict[str, str]] | None = None,
    ) -> str:
        """Respond to a user message; safety decisions belong to the supervisor."""
        self.context = self._clean_context(conversation or self.context)
        if not self.context or self.context[-1] != {"role": "user", "content": message[:2000]}:
            self.context.append({"role": "user", "content": message[:2000]})
        context_text = self._format_context(self.context[-8:])
        prompt = (
            "You are a compassionate, non-clinical emotional support assistant. Answer in 2-5 short sentences. "
            "Acknowledge feelings without judgement or stereotypes, invite the person to express more, and offer "
            "at most one simple optional activity. Never diagnose, recommend medication, or claim to assess risk. "
            "You are not a substitute for professional support.\n"
        )
        if mood_context:
            prompt += "Optional self-reported context: " + json.dumps(mood_context, ensure_ascii=False) + "\n"
        prompt += f"Conversation so far:\n{context_text}\nAssistant:"
        if self.mode == "local":
            answer = self._ollama_chat(self.context[-8:], prompt)
            if answer:
                self.context.append({"role": "assistant", "content": answer})
                return answer
            self.mode = "mock"
        answer = self._mock_response(message, mood_context)
        self.context.append({"role": "assistant", "content": answer})
        return answer

    @staticmethod
    def _clean_context(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Keep only valid user/assistant messages and bound their size."""
        cleaned = []
        for item in messages[-8:]:
            role = item.get("role")
            content = item.get("content", "")
            if role in {"user", "assistant"} and isinstance(content, str):
                cleaned.append({"role": role, "content": content[:2000]})
        return cleaned

    @staticmethod
    def _format_context(messages: list[dict[str, str]]) -> str:
        return "\n".join(f"{item['role'].title()}: {item['content']}" for item in messages)

    def _ollama_chat(self, messages: list[dict[str, str]], system_prompt: str) -> str | None:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "stream": False,
            "options": {"temperature": 0.7},
        }
        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
            answer = result.get("message", {}).get("content", "").strip()
            return answer or None
        except (HTTPError, URLError, TimeoutError, OSError, ValueError, AttributeError):
            return None

    @staticmethod
    def _mock_response(message: str, mood_context: dict[str, Any] | None) -> str:
        score = mood_context.get("mood_score") if mood_context else None
        opening = (
            "That sounds like a lot to carry."
            if isinstance(score, (int, float)) and score <= 4
            else "Thank you for sharing that with me."
        )
        if not message.strip():
            return "I’m here with you. What feels most important to talk about right now?"
        return (
            f"{opening} You do not have to figure everything out at once. "
            "If it feels manageable, you could take one small pause or reach out to someone you trust. "
            "Would you like to tell me a little more?"
        )
