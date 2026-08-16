"""mini-swe-agent Model implementation backed by the `claude` CLI (`claude -p`).

The CLI is used as a pure text-completion engine: all of its own tools are
disabled and it is limited to a single turn. The running conversation of the
mini-swe-agent episode is serialized into one prompt; the system message is
passed via --system-prompt. Cost/usage are read from --output-format json.
"""

import json
import subprocess
import time

from pydantic import BaseModel

from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.utils.actions_text import format_observation_messages, parse_regex_actions

TRANSCRIPT_HEADER = (
    "You are continuing an interactive session. The transcript so far is below. "
    "Write ONLY the next assistant reply: a THOUGHT section and exactly ONE bash "
    "code block, then STOP immediately after the closing triple backticks. "
    "Do not repeat the transcript, do not write role headers like '### User:' or "
    "'### Assistant:', and NEVER invent or simulate the user's next message or "
    "command outputs — the real command output will be provided to you in the "
    "next turn.\n\n"
)


class ClaudeCliModelConfig(BaseModel):
    model_name: str = "claude-haiku-4-5-20251001"
    claude_binary: str = "claude"
    call_timeout_seconds: int = 600
    max_retries: int = 3
    action_regex: str = r"```mswea_bash_command\s*\n(.*?)\n```"
    format_error_template: str = (
        "Please always provide EXACTLY ONE action in triple backticks, found {{actions|length}} actions."
    )
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )


class ClaudeCliModel:
    def __init__(self, **kwargs):
        self.config = ClaudeCliModelConfig(**kwargs)
        self.n_calls = 0
        self.cost = 0.0

    # --- prompt serialization -------------------------------------------------
    @staticmethod
    def _content_str(content) -> str:
        if isinstance(content, list):  # multimodal-style content blocks
            return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
        return str(content)

    def _build_prompt(self, messages: list[dict]) -> tuple[str, str]:
        system = ""
        parts = [TRANSCRIPT_HEADER]
        for msg in messages:
            role, content = msg["role"], self._content_str(msg["content"])
            if role == "system":
                system = content
                continue
            label = {"user": "### User:", "assistant": "### Assistant:"}.get(role, f"### {role}:")
            parts.append(f"{label}\n{content}\n")
        return system, "\n".join(parts)

    # --- CLI invocation -------------------------------------------------------
    def _call_cli(self, system: str, prompt: str) -> dict:
        cmd = [
            self.config.claude_binary,
            "-p", prompt,
            "--model", self.config.model_name,
            "--system-prompt", system + "\nYou have no tools available. Reply in plain text only.",
            "--disallowedTools", "*",
            "--max-turns", "1",
            "--no-session-persistence",
            "--output-format", "json",
        ]
        last_err = None
        for attempt in range(self.config.max_retries):
            try:
                import os

                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=self.config.call_timeout_seconds,
                    env=os.environ | {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "8000"},
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    data = json.loads(proc.stdout)
                    if not data.get("is_error") and data.get("result", "").strip():
                        return data
                    last_err = f"CLI returned error or empty result: {str(data)[:500]}"
                else:
                    last_err = f"exit={proc.returncode} stderr={proc.stderr[:500]}"
            except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                last_err = repr(e)
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"claude CLI failed after {self.config.max_retries} attempts: {last_err}")

    # --- Model protocol -------------------------------------------------------
    def query(self, messages: list[dict], **kwargs) -> dict:
        system, prompt = self._build_prompt(messages)
        data = self._call_cli(system, prompt)
        content = data.get("result", "")
        # Defensive: if the model hallucinated a continuation of the dialogue,
        # keep only its own first reply.
        for stop in ("\n### User:", "\n### Assistant:", "\n### System:"):
            idx = content.find(stop)
            if idx != -1:
                content = content[:idx]
        cost = float(data.get("total_cost_usd") or 0.0)
        self.n_calls += 1
        self.cost += cost
        GLOBAL_MODEL_STATS.add(cost)
        extra_common = {
            "cost": cost,
            "timestamp": time.time(),
            "usage": data.get("usage", {}),
            "duration_api_ms": data.get("duration_api_ms"),
        }
        from minisweagent.exceptions import FormatError

        try:
            actions = parse_regex_actions(
                content,
                action_regex=self.config.action_regex,
                format_error_template=self.config.format_error_template,
                template_kwargs={"finish_reason": data.get("stop_reason") or ""},
            )
        except FormatError as e:
            e.messages[0].setdefault("extra", {}).update(extra_common)
            e.messages[0]["extra"]["response"] = content
            raise
        return {
            "role": "assistant",
            "content": content,
            "extra": {"actions": actions, **extra_common},
        }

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
