import json
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class LLMConfig:
    provider: str  # "gemini" | "chatgpt" | "copilot" | "claude"
    model: str
    temperature: float = 0.2
    max_tokens: Optional[int] = None  # None = use safe provider/model default


DEFAULT_MODELS: Dict[str, str] = {
    "gemini": os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
    "chatgpt": os.getenv("OPENAI_MODEL", "gpt-4o"),
    "copilot": os.getenv("COPILOT_MODEL", "gpt-4o"),
    "claude": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
}


class BaseLLMSession(ABC):
    """Independent LLM session created per stage to prevent context contamination."""

    def __init__(self, config: LLMConfig):
        self.config = config

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Execute a single clean generation request and return raw text."""
        raise NotImplementedError


class GeminiSession(BaseLLMSession):
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        from google import genai

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError("Set GEMINI_API_KEY (or GOOGLE_API_KEY) for Gemini.")
        self.client = genai.Client(api_key=api_key)

    @staticmethod
    def _extract_gemini_text(response: Any) -> str:
        text = getattr(response, "text", None)
        if text and text.strip():
            return text

        # Fallback: manually collect non-thought text parts from candidates
        candidates = getattr(response, "candidates", None) or []
        parts_text = []
        for cand in candidates:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                if getattr(part, "thought", False):
                    continue
                part_text = getattr(part, "text", None)
                if part_text:
                    parts_text.append(part_text)
        return "".join(parts_text)

    @staticmethod
    def _describe_empty_response(response: Any) -> str:
        candidates = getattr(response, "candidates", None) or []
        finish_reasons = [str(getattr(c, "finish_reason", None)) for c in candidates]
        prompt_feedback = getattr(response, "prompt_feedback", None)
        usage = getattr(response, "usage_metadata", None)
        return (
            f"finish_reasons={finish_reasons}, "
            f"prompt_feedback={prompt_feedback}, "
            f"usage={usage}"
        )

    def _call_once(
        self,
        system_prompt: str,
        user_prompt: str,
        max_output_tokens: Optional[int],
    ) -> Any:
        from google.genai import types

        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": self.config.temperature,
        }
        if max_output_tokens is not None:
            cfg_kwargs["max_output_tokens"] = max_output_tokens

        return self.client.models.generate_content(
            model=self.config.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(**cfg_kwargs),
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        # Avoid choking Gemini thinking models with a low 8192 token cap
        effective_max = self.config.max_tokens
        if effective_max is not None and effective_max <= 8192 and (
            "2.5" in self.config.model or "3." in self.config.model or "3-" in self.config.model
        ):
            effective_max = None

        response = self._call_once(system_prompt, user_prompt, effective_max)
        text = self._extract_gemini_text(response)
        if text.strip():
            return text

        # If a custom cap caused MAX_TOKENS before visible text appeared, retry uncapped once
        diagnostics = self._describe_empty_response(response)
        if effective_max is not None and "MAX_TOKENS" in diagnostics:
            response = self._call_once(system_prompt, user_prompt, None)
            text = self._extract_gemini_text(response)
            if text.strip():
                return text
            diagnostics = self._describe_empty_response(response)

        raise RuntimeError(
            f"Gemini model '{self.config.model}' returned empty text ({diagnostics})."
        )


def _extract_openai_text(response: Any, provider_label: str, model: str) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        raise RuntimeError(f"{provider_label} model '{model}' returned no choices.")

    choice = choices[0]
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None)

    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
            for part in content
        )

    if content and str(content).strip():
        return str(content)

    finish_reason = getattr(choice, "finish_reason", None)
    refusal = getattr(message, "refusal", None)
    usage = getattr(response, "usage", None)
    raise RuntimeError(
        f"{provider_label} model '{model}' returned empty content "
        f"(finish_reason={finish_reason}, refusal={refusal}, usage={usage})."
    )


def _build_openai_kwargs(
    config: LLMConfig, system_prompt: str, user_prompt: str
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    model_lower = config.model.lower()
    is_reasoning_model = model_lower.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))

    if is_reasoning_model:
        kwargs["max_completion_tokens"] = max(config.max_tokens or 16384, 16384)
    else:
        kwargs["temperature"] = config.temperature
        kwargs["max_tokens"] = config.max_tokens or 16384

    return kwargs


class ChatGPTSession(BaseLLMSession):
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError("Set OPENAI_API_KEY for ChatGPT.")
        self.client = OpenAI(api_key=api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        kwargs = _build_openai_kwargs(self.config, system_prompt, user_prompt)
        response = self.client.chat.completions.create(**kwargs)
        return _extract_openai_text(response, "ChatGPT", self.config.model)


class CopilotSession(BaseLLMSession):
    """
    Supports Microsoft Copilot / Azure OpenAI (when AZURE_OPENAI_ENDPOINT is set)
    or GitHub Models / Copilot API (via GITHUB_TOKEN).
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        azure_key = os.getenv("AZURE_OPENAI_API_KEY")
        github_token = os.getenv("GITHUB_TOKEN") or os.getenv("COPILOT_API_KEY")

        if azure_endpoint and azure_key:
            from openai import AzureOpenAI

            self.client = AzureOpenAI(
                azure_endpoint=azure_endpoint,
                api_key=azure_key,
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            )
        elif github_token:
            from openai import OpenAI

            base_url = os.getenv(
                "COPILOT_BASE_URL", "https://models.inference.ai.azure.com"
            )
            self.client = OpenAI(base_url=base_url, api_key=github_token)
        else:
            raise EnvironmentError(
                "For Copilot, set either (AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY) "
                "or GITHUB_TOKEN."
            )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        kwargs = _build_openai_kwargs(self.config, system_prompt, user_prompt)
        response = self.client.chat.completions.create(**kwargs)
        return _extract_openai_text(response, "Copilot", self.config.model)


class ClaudeSession(BaseLLMSession):
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        from anthropic import Anthropic

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("Set ANTHROPIC_API_KEY for Claude.")
        self.client = Anthropic(api_key=api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens or 16384,
            temperature=self.config.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(
            block.text
            for block in response.content
            if getattr(block, "type", "") == "text"
        )
        if text.strip():
            return text

        stop_reason = getattr(response, "stop_reason", None)
        usage = getattr(response, "usage", None)
        block_types = [getattr(b, "type", type(b).__name__) for b in response.content]
        raise RuntimeError(
            f"Claude model '{self.config.model}' returned empty text "
            f"(stop_reason={stop_reason}, block_types={block_types}, usage={usage})."
        )


class LLMFactory:
    """Factory that always provisions an isolated session per stage invocation."""

    _PROVIDERS = {
        "gemini": GeminiSession,
        "chatgpt": ChatGPTSession,
        "copilot": CopilotSession,
        "claude": ClaudeSession,
    }

    def __init__(self, config: LLMConfig):
        provider_key = config.provider.lower().strip()
        if provider_key not in self._PROVIDERS:
            raise ValueError(
                f"Unsupported provider '{config.provider}'. "
                f"Choose from: {list(self._PROVIDERS.keys())}"
            )
        self.config = config
        self._session_cls = self._PROVIDERS[provider_key]

    def create_session(self) -> BaseLLMSession:
        """Instantiate a fresh LLM session with zero prior conversation history."""
        return self._session_cls(self.config)


def extract_json_block(text: str) -> Dict[str, Any]:
    """Extract and parse a JSON object from an LLM response (handles markdown fences)."""
    if not text or not text.strip():
        raise ValueError("Cannot extract JSON from an empty LLM response.")

    fenced = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE
    )
    candidate = fenced.group(1) if fenced else text.strip()

    if not fenced:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end != -1:
            candidate = candidate[start : end + 1]

    return json.loads(candidate)


def extract_python_code(text: Optional[str]) -> str:
    """Extract Python source code from markdown code fences or return raw text."""
    if not text:
        return ""

    blocks = re.findall(
        r"```(?:python|py)\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE
    )
    if blocks:
        return max(blocks, key=len).strip()

    generic = re.findall(r"```\s*\n?(.*?)```", text, re.DOTALL)
    if generic:
        return max(generic, key=len).strip()

    # Handle an unclosed leading fence (e.g., if truncated near the end)
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:python|py)?\s*\n?", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\n?```\s*$", "", stripped)
        return stripped.strip()

    return stripped