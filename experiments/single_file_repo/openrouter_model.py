"""mini-swe-agent Model implementation backed by the OpenRouter chat-completions API.

Reads the API key from OPENROUTER_API_KEY. Model and provider routing are
configurable; by default requests are pinned to the official DeepSeek provider
with fallbacks disabled ("官方的服务器").
"""

import json
import os
import time
import urllib.request

from pydantic import BaseModel

from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.utils.actions_text import format_observation_messages, parse_regex_actions

API_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterModelConfig(BaseModel):
    model_name: str = "deepseek/deepseek-v4-flash"
    provider_order: list[str] = ["DeepSeek"]
    allow_fallbacks: bool = False
    temperature: float = 0.0
    max_tokens: int = 8000
    call_timeout_seconds: int = 600
    max_retries: int = 5
    action_regex: str = r"```mswea_bash_command\s*\n(.*?)\n```"
    format_error_template: str = (
        "Please always provide EXACTLY ONE action in triple backticks, found {{actions|length}} actions."
    )
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )


class OpenRouterModel:
    def __init__(self, **kwargs):
        self.config = OpenRouterModelConfig(**kwargs)
        self.n_calls = 0
        self.cost = 0.0
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")

    def _call_api(self, messages: list[dict]) -> dict:
        payload = {
            "model": self.config.model_name,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "usage": {"include": True},
        }
        if self.config.provider_order:
            payload["provider"] = {
                "order": self.config.provider_order,
                "allow_fallbacks": self.config.allow_fallbacks,
            }
        req = urllib.request.Request(
            API_URL,
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_err = None
        for attempt in range(self.config.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.config.call_timeout_seconds) as resp:
                    data = json.loads(resp.read().decode())
                if data.get("choices"):
                    return data
                last_err = f"no choices: {str(data)[:500]}"
            except Exception as e:  # noqa: BLE001 - retry on any transport error
                body = ""
                if hasattr(e, "read"):
                    try:
                        body = e.read().decode()[:500]
                    except Exception:
                        pass
                last_err = f"{e!r} {body}"
            time.sleep(min(60, 5 * 2**attempt))
        raise RuntimeError(f"OpenRouter call failed after {self.config.max_retries} attempts: {last_err}")

    def query(self, messages: list[dict], **kwargs) -> dict:
        data = self._call_api(messages)
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        usage = data.get("usage", {})
        cost = float(usage.get("cost") or 0.0)
        self.n_calls += 1
        self.cost += cost
        GLOBAL_MODEL_STATS.add(cost)
        extra_common = {
            "cost": cost,
            "timestamp": time.time(),
            "usage": usage,
            "provider": data.get("provider"),
            "finish_reason": choice.get("finish_reason"),
        }
        from minisweagent.exceptions import FormatError

        try:
            actions = parse_regex_actions(
                content,
                action_regex=self.config.action_regex,
                format_error_template=self.config.format_error_template,
                template_kwargs={"finish_reason": choice.get("finish_reason") or ""},
            )
        except FormatError as e:
            e.messages[0].setdefault("extra", {}).update(extra_common)
            e.messages[0]["extra"]["response"] = content
            raise
        return {"role": "assistant", "content": content, "extra": {"actions": actions, **extra_common}}

    def format_message(self, **kwargs) -> dict:
        return kwargs

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        return format_observation_messages(
            outputs, observation_template=self.config.observation_template, template_vars=template_vars
        )

    def get_template_vars(self, **kwargs) -> dict:
        return self.config.model_dump() | {"n_model_calls": self.n_calls, "model_cost": self.cost} | kwargs

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": self.config.model_dump(mode="json"),
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }
