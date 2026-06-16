"""Shared client factory with unified Anthropic / OpenAI support.

Config format (inspired by tiny-agent's provider design):

{
  // Default provider settings (used when a model has no explicit provider config)
  "env": {
    "ANTHROPIC_AUTH_TOKEN": "...",
    "ANTHROPIC_BASE_URL": "...",
    "ANTHROPIC_CUSTOM_HEADERS": "header_name:header_value",
    "ANTHROPIC_MODEL": "..."
  },

  // Named model configurations for benchmarking different models
  "models": {
    "claude-sonnet": {
      "model": "claude-sonnet-4-20250514",
      "provider": "anthropic",          // "anthropic" (default) or "openai"
      "api_key_env": "MY_API_KEY",      // env var NAME holding the key (preferred)
      "api_key": "...",                 // or inline key (falls back to env)
      "base_url": "...",                // optional, falls back to env
      "custom_headers": "...",          // optional, falls back to env
      "judge_model": "..."             // optional, override judge model
    },
    "qianfan/ernie5": {
      "model": "ernie-5.0",
      "provider": "openai",
      "api_key_env": "QIANFAN_KEY",
      "base_url": "https://qianfan.baidubce.com/v2"
    }
  }
}

Security note: prefer "api_key_env" over "api_key" — it stores the env var
name, not the secret itself, so config.json can be safely committed to VCS.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import httpx

import anthropic

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config.json"

_config: dict = {}


# =========================================================================
# Normalized response types (match Anthropic attribute names)
# =========================================================================


@dataclass
class TextBlock:
    text: str = ""
    type: str = "text"


@dataclass
class ToolUseBlock:
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)
    type: str = "tool_use"


@dataclass
class NormalizedResponse:
    content: list[TextBlock | ToolUseBlock]
    stop_reason: str  # "end_turn" | "tool_use" | "max_tokens"


# =========================================================================
# ModelConfig
# =========================================================================


@dataclass
class ModelConfig:
    """Resolved configuration for a specific model."""

    name: str  # the key used in --model
    model: str  # the actual model ID sent to the API
    api_key: str | None
    base_url: str | None
    custom_headers: str | None
    judge_model: str | None  # optional override for the judge
    proxy: str | None = None  # per-model proxy URL (some providers need it, some don't)
    provider: str = "anthropic"  # "anthropic" or "openai"
    api_key_env: str | None = None  # env var name the api_key came from (for auth method detection)


def load_config() -> dict:
    """Load config.json and inject its env section into os.environ."""
    global _config

    if not CONFIG_FILE.exists():
        _config = {}
        return _config

    _config = json.loads(CONFIG_FILE.read_text())
    env = _config.get("env", {})

    # Inject into os.environ (don't overwrite existing env vars)
    for key, value in env.items():
        if key not in os.environ:
            os.environ[key] = value

    # Map ANTHROPIC_AUTH_TOKEN → ANTHROPIC_API_KEY for the SDK
    if "ANTHROPIC_AUTH_TOKEN" in env and "ANTHROPIC_API_KEY" not in os.environ:
        os.environ["ANTHROPIC_API_KEY"] = env["ANTHROPIC_AUTH_TOKEN"]

    return _config


def get_default_model() -> str:
    """Return the default model from config or fallback."""
    return os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")


def get_max_tokens() -> int | None:
    """Return max_tokens from config. -1 means use provider default (returns None)."""
    val = int(_config.get("max_tokens", 4096))
    return None if val == -1 else val


def get_max_turns() -> int:
    """Return max_turns from config or default 15."""
    return int(_config.get("max_turns", 15))


def get_api_timeout() -> float:
    """Return api_timeout (seconds) from config or default 30."""
    return float(_config.get("api_timeout", 30))


def get_max_retries() -> int:
    """Return max_retries from config or default 3."""
    return int(_config.get("max_retries", 3))


def get_max_per_file() -> int:
    """Return max_per_file from config or default 2."""
    return int(_config.get("max_per_file", 2))


def get_judge_samples() -> int:
    """Return judge_samples from config or default 1.

    When > 1, the judge runs multiple times per answer and takes the median.
    """
    return int(_config.get("judge_samples", 1))


def get_verify_max_tokens() -> int | None:
    """Return verify_max_tokens from config. -1 means use provider default (returns None)."""
    val = int(_config.get("verify_max_tokens", 2048))
    return None if val == -1 else val


def list_configured_models() -> list[str]:
    """Return the names of all models defined in config.json."""
    return list(_config.get("models", {}).keys())


def _detect_provider(entry: dict) -> str:
    """Auto-detect provider from config entry.

    Explicit "provider" wins.  Otherwise, if base_url ends with /v1 or /v2
    it's likely an OpenAI-compatible endpoint.
    """
    if "provider" in entry:
        return entry["provider"]  # "anthropic", "openai", or "libinfer"
    base_url = entry.get("base_url", "")
    if base_url.rstrip("/").endswith(("/v1", "/v2")):
        return "openai"
    return "anthropic"


def resolve_model(name: str) -> ModelConfig:
    """Resolve a model name to its full configuration.

    Lookup order:
    1. Exact match on config key (e.g. "huggingface/glm-5")
    2. Match on the 'model' field value (e.g. "zai-org/GLM-5")
    3. Fallback: treat 'name' as a raw model ID with the default provider.
    """
    models_cfg = _config.get("models", {})

    # 1. Exact key match
    matched_key = None
    if name in models_cfg:
        matched_key = name
    else:
        # 2. Match by model field value
        for key, entry in models_cfg.items():
            if entry.get("model") == name:
                matched_key = key
                break

    if matched_key is not None:
        entry = models_cfg[matched_key]
        # Resolve api_key: prefer api_key_env (env var name) over inline api_key
        api_key = None
        api_key_env_name = entry.get("api_key_env")
        if api_key_env_name:
            api_key = os.environ.get(api_key_env_name)
        if not api_key:
            api_key = entry.get("api_key")
            api_key_env_name = None  # inline key, no env var
        return ModelConfig(
            name=matched_key,
            model=entry.get("model", name),
            api_key=api_key,
            base_url=entry.get("base_url"),
            custom_headers=entry.get("custom_headers"),
            judge_model=entry.get("judge_model"),
            proxy=entry.get("proxy"),
            provider=_detect_provider(entry),
            api_key_env=api_key_env_name,
        )

    # Not found — fail with a helpful message
    available_keys = list(models_cfg.keys())
    model_ids = [e.get("model", k) for k, e in models_cfg.items()]
    lines = [f"Model '{name}' not found in config.json."]
    if available_keys:
        lines.append("Available models (use config key or model ID):")
        for key in available_keys:
            mid = models_cfg[key].get("model", key)
            lines.append(f"  {key}  →  {mid}")
    else:
        lines.append("No models configured. Add entries to the 'models' section in config.json.")
    raise ValueError("\n".join(lines))


# =========================================================================
# UnifiedClient
# =========================================================================


class UnifiedClient:
    """Thin wrapper that normalizes Anthropic and OpenAI SDK calls."""

    def __init__(
        self,
        raw_client,
        provider: str = "anthropic",
        *,
        libinfer_url: str | None = None,
        libinfer_key: str | None = None,
    ):
        self._raw = raw_client
        self.provider = provider
        # libinfer conversation state (one client per task, so state is isolated)
        self._libinfer_url = libinfer_url
        self._libinfer_key = libinfer_key
        self._libinfer_infer_id: str | None = None
        self._libinfer_msg_len: int = 0

    # -- public API --------------------------------------------------------

    async def create_message(
        self,
        *,
        model: str,
        max_tokens: int | None = None,
        messages: list[dict],
        system: str | None = None,
        tools: list[dict] | None = None,
    ) -> NormalizedResponse:
        if self.provider == "libinfer":
            return await self._libinfer_call(
                model=model,
                max_tokens=max_tokens,
                messages=messages,
                system=system,
                tools=tools,
            )
        if self.provider == "openai":
            return await self._openai_call(
                model=model,
                max_tokens=max_tokens,
                messages=messages,
                system=system,
                tools=tools,
            )
        return await self._anthropic_call(
            model=model,
            max_tokens=max_tokens,
            messages=messages,
            system=system,
            tools=tools,
        )

    # -- Anthropic path ----------------------------------------------------

    async def _anthropic_call(self, **kwargs) -> NormalizedResponse:
        # Strip None values — some proxies choke on "system": null / "tools": null
        # But max_tokens is required by Anthropic API — default to 4096 if omitted
        if kwargs.get("max_tokens") is None:
            kwargs["max_tokens"] = 4096
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        resp = await self._raw.messages.create(**kwargs)
        blocks: list[TextBlock | ToolUseBlock] = []
        for b in resp.content or []:
            if b.type == "text":
                blocks.append(TextBlock(text=b.text))
            elif b.type == "tool_use":
                blocks.append(
                    ToolUseBlock(
                        id=b.id,
                        name=b.name,
                        input=b.input,
                    )
                )
        return NormalizedResponse(content=blocks, stop_reason=resp.stop_reason or "end_turn")

    # -- libinfer path (direct REST, no SDK import) -------------------------

    async def _libinfer_call(
        self,
        *,
        model: str,
        max_tokens: int | None = None,
        messages: list[dict],
        system: str | None = None,
        tools: list[dict] | None = None,
    ) -> NormalizedResponse:
        """Call libinfer REST API with previous_response_id for multi-turn tool use.

        First turn: sends query + system + tools → gets infer_id.
        Continuation turns: sends only new tool results + previous_response_id.
        The server reconstructs full conversation context from the infer_id chain.
        """
        url = self._libinfer_url
        key = self._libinfer_key

        # Detect new conversation (single user message = fresh start)
        if len(messages) <= 1 or self._libinfer_infer_id is None:
            self._libinfer_infer_id = None
            self._libinfer_msg_len = 0

            # First turn: send query and system prompt
            user_content = messages[0]["content"] if messages else ""
            request: dict = {"model": model}
            if isinstance(user_content, str) and user_content:
                request["query"] = user_content
            if system:
                request["system"] = system
        else:
            # Continuation: send only new messages with previous_response_id
            new_msgs = self._extract_libinfer_messages(messages[self._libinfer_msg_len:])
            request = {
                "model": model,
                "messages": new_msgs,
                "previous_response_id": self._libinfer_infer_id,
            }

        if tools:
            request["tools"] = self._convert_tools_to_libinfer(tools)
            # Omit tool_choice — Claude and some reasoning models reject explicit
            # tool_choice="auto". The server default is auto anyway.
        if max_tokens is not None:
            request["max_tokens"] = max_tokens

        # Strip None values (but keep max_tokens=0, temperature=0 etc.)
        request = {k: v for k, v in request.items() if v is not None}

        def _sync_post():
            resp = httpx.post(
                f"{url}/api/infer",
                json=request,
                headers={"Authorization": f"Bearer {key}"},
                timeout=300.0,
            )
            return resp.status_code, resp.text

        http_status, body = await asyncio.to_thread(_sync_post)

        try:
            result = json.loads(body)
        except json.JSONDecodeError:
            dummy_request = httpx.Request("POST", f"{url}/api/infer")
            dummy_resp = httpx.Response(http_status or 500, request=dummy_request)
            raise anthropic.InternalServerError(
                message=f"libinfer non-JSON response (HTTP {http_status}): {body[:300]}",
                response=dummy_resp,
                body=None,
            )

        if result.get("status") != "finished":
            error = result.get("error", body[:300])
            error_lower = str(error).lower()
            # Build a dummy httpx response so anthropic SDK exceptions don't crash
            dummy_request = httpx.Request("POST", f"{url}/api/infer")
            if "rate" in error_lower or "limit" in error_lower or http_status == 429:
                dummy_resp = httpx.Response(429, request=dummy_request)
                raise anthropic.RateLimitError(
                    message=f"libinfer: {error}",
                    response=dummy_resp,
                    body=None,
                )
            dummy_resp = httpx.Response(http_status or 500, request=dummy_request)
            raise anthropic.InternalServerError(
                message=f"libinfer: {error}",
                response=dummy_resp,
                body=None,
            )

        # Update conversation state — infer_id is in meta.infer_id
        meta = result.get("meta") or {}
        self._libinfer_infer_id = meta.get("infer_id") or result.get("infer_id")
        self._libinfer_msg_len = len(messages)

        return self._parse_libinfer_response(result)

    @staticmethod
    def _convert_tools_to_libinfer(tools: list[dict]) -> list[dict]:
        """Anthropic tool schema → libinfer tool schema (input_schema → parameters)."""
        return [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {}),
            }
            for t in tools
        ]

    @staticmethod
    def _extract_libinfer_messages(new_msgs: list[dict]) -> list[dict]:
        """Convert new Anthropic-format messages to libinfer format.

        Skips assistant messages (server has them via previous_response_id).
        Converts tool_result blocks to {"role": "tool", "id": ..., "content": ...}.
        """
        result: list[dict] = []
        for msg in new_msgs:
            role = msg.get("role")
            content = msg.get("content")

            if role == "assistant":
                continue  # server reconstructs from previous_response_id

            if role == "user" and isinstance(content, list):
                # Tool result blocks
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        tc = block.get("content", "")
                        if block.get("is_error"):
                            tc = f"[ERROR] {tc}"
                        result.append({
                            "role": "tool",
                            "id": block["tool_use_id"],
                            "content": tc or "",
                        })
            elif role == "user" and isinstance(content, str):
                # Plain text message (e.g. budget warning)
                result.append({"role": "user", "content": content})

        return result

    @staticmethod
    def _parse_libinfer_response(result: dict) -> NormalizedResponse:
        """Convert libinfer response dict to NormalizedResponse."""
        blocks: list[TextBlock | ToolUseBlock] = []

        text = result.get("response", "")
        if text:
            blocks.append(TextBlock(text=text))

        tool_calls = result.get("tool_calls") or []
        for tc in tool_calls:
            try:
                parsed_input = json.loads(tc.get("arguments", "{}"))
            except (json.JSONDecodeError, TypeError):
                parsed_input = {}
            blocks.append(ToolUseBlock(
                id=tc.get("id", ""),
                name=tc.get("name", ""),
                input=parsed_input,
            ))

        stop_reason = "tool_use" if tool_calls else "end_turn"
        return NormalizedResponse(content=blocks, stop_reason=stop_reason)

    # -- OpenAI path -------------------------------------------------------

    async def _openai_call(
        self,
        *,
        model: str,
        max_tokens: int | None = None,
        messages: list[dict],
        system: str | None = None,
        tools: list[dict] | None = None,
    ) -> NormalizedResponse:
        import openai as _openai

        oai_messages = self._convert_messages_to_openai(messages, system)
        oai_tools = self._convert_tools_to_openai(tools) if tools else None

        call_kwargs: dict = dict(
            model=model,
            messages=oai_messages,
        )
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens
        if oai_tools:
            call_kwargs["tools"] = oai_tools

        try:
            resp = await self._raw.chat.completions.create(**call_kwargs)
        except _openai.RateLimitError as exc:
            raise anthropic.RateLimitError(
                message=str(exc),
                response=getattr(exc, "response", None),  # type: ignore[arg-type]
                body=None,
            ) from exc
        except _openai.InternalServerError as exc:
            raise anthropic.InternalServerError(
                message=str(exc),
                response=getattr(exc, "response", None),  # type: ignore[arg-type]
                body=None,
            ) from exc

        return self._convert_openai_response(resp)

    # -- conversion helpers ------------------------------------------------

    @staticmethod
    def _convert_tools_to_openai(tools: list[dict]) -> list[dict]:
        """Anthropic tool schema → OpenAI function-calling schema."""
        oai_tools = []
        for tool in tools:
            oai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("input_schema", {}),
                    },
                }
            )
        return oai_tools

    @staticmethod
    def _convert_messages_to_openai(
        messages: list[dict],
        system: str | None = None,
    ) -> list[dict]:
        """Anthropic message list → OpenAI message list."""
        oai: list[dict] = []

        if system:
            oai.append({"role": "system", "content": system})

        for msg in messages:
            role = msg["role"]
            content = msg.get("content")

            # Simple string content
            if isinstance(content, str):
                oai.append({"role": role, "content": content})
                continue

            # List content (Anthropic block format)
            if isinstance(content, list):
                # Check what kinds of blocks are in this list
                has_tool_result = any((isinstance(b, dict) and b.get("type") == "tool_result") for b in content)
                has_tool_use = any((isinstance(b, dict) and b.get("type") == "tool_use") for b in content)

                if has_tool_result:
                    # User message containing tool_result blocks →
                    # separate {"role": "tool", ...} messages
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "tool_result":
                            tool_content = block.get("content", "")
                            if block.get("is_error"):
                                tool_content = f"[ERROR] {tool_content}"
                            oai.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": block["tool_use_id"],
                                    "content": tool_content,
                                }
                            )
                elif has_tool_use:
                    # Assistant message with tool_use blocks →
                    # {"role": "assistant", "tool_calls": [...]}
                    text_parts = []
                    tool_calls = []
                    for block in content:
                        if isinstance(block, dict):
                            if block.get("type") == "text":
                                text_parts.append(block.get("text", ""))
                            elif block.get("type") == "tool_use":
                                tool_calls.append(
                                    {
                                        "id": block["id"],
                                        "type": "function",
                                        "function": {
                                            "name": block["name"],
                                            "arguments": json.dumps(block.get("input", {})),
                                        },
                                    }
                                )
                    assistant_msg: dict = {"role": "assistant"}
                    if text_parts:
                        assistant_msg["content"] = "".join(text_parts)
                    else:
                        assistant_msg["content"] = None
                    if tool_calls:
                        assistant_msg["tool_calls"] = tool_calls
                    oai.append(assistant_msg)
                else:
                    # Generic list of text blocks
                    text = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
                    oai.append({"role": role, "content": text})
                continue

            # Fallback
            oai.append({"role": role, "content": str(content) if content else ""})

        return oai

    @staticmethod
    def _convert_openai_response(resp) -> NormalizedResponse:
        """OpenAI ChatCompletion → NormalizedResponse."""
        if not resp.choices:
            return NormalizedResponse(content=[], stop_reason="end_turn")

        choice = resp.choices[0]
        msg = choice.message

        blocks: list[TextBlock | ToolUseBlock] = []

        if msg.content:
            blocks.append(TextBlock(text=msg.content))

        if msg.tool_calls:
            for tc in msg.tool_calls:
                func = getattr(tc, "function", None)
                if func is None:
                    continue
                try:
                    parsed_input = json.loads(func.arguments)
                except (json.JSONDecodeError, TypeError):
                    parsed_input = {}
                blocks.append(
                    ToolUseBlock(
                        id=tc.id or "",
                        name=func.name or "",
                        input=parsed_input,
                    )
                )

        # Map finish_reason
        reason_map = {
            "stop": "end_turn",
            "tool_calls": "tool_use",
            "length": "max_tokens",
        }
        stop_reason = reason_map.get(choice.finish_reason, choice.finish_reason or "end_turn")

        return NormalizedResponse(content=blocks, stop_reason=stop_reason)


# =========================================================================
# Client factory
# =========================================================================


def _build_anthropic_kwargs(model_cfg: ModelConfig | None = None) -> dict:
    """Build kwargs for AsyncAnthropic from a ModelConfig or env defaults.

    Auth: uses ``auth_token`` (``Authorization: Bearer``) which works with
    both the official Anthropic API and proxy endpoints like libinfer.
    """
    kwargs: dict = {}

    # Disable the SDK's own HTTP timeout — we manage timeouts ourselves
    # via asyncio.wait_for in api_call_with_retry.  Without this the SDK
    # raises "Streaming is required for operations that may take longer
    # than 10 minutes" as a pre-flight check.
    kwargs["timeout"] = httpx.Timeout(None, connect=10.0)

    # Resolve the API key
    key_value: str | None = None
    if model_cfg and model_cfg.api_key:
        key_value = model_cfg.api_key
    else:
        key_value = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")

    if key_value:
        # Use auth_token (Bearer) — compatible with both official API and proxies.
        # Don't set api_key — a dummy value causes the SDK to send x-api-key
        # which some proxies reject.
        kwargs["auth_token"] = key_value

    if model_cfg and model_cfg.base_url:
        kwargs["base_url"] = model_cfg.base_url
    else:
        base_url = os.environ.get("ANTHROPIC_BASE_URL")
        if base_url:
            kwargs["base_url"] = base_url

    # Only fall back to env headers when no model config is provided.
    # When a model is explicitly configured, env-level headers (e.g.
    # Ducc's comate_custom_header) can interfere with the proxy.
    if model_cfg and model_cfg.custom_headers:
        raw_headers = model_cfg.custom_headers
    elif not model_cfg:
        raw_headers = os.environ.get("ANTHROPIC_CUSTOM_HEADERS")
    else:
        raw_headers = None
    if raw_headers:
        sep = raw_headers.find(":")
        if sep > 0:
            header_name = raw_headers[:sep].strip()
            header_value = raw_headers[sep + 1 :].strip()
            kwargs["default_headers"] = {header_name: header_value}

    return kwargs


# Keep old name as alias for backward compatibility in tests
_build_client_kwargs = _build_anthropic_kwargs


def get_client(model_cfg: ModelConfig | None = None) -> UnifiedClient:
    """Build a UnifiedClient, optionally for a specific model config."""
    provider = model_cfg.provider if model_cfg else "anthropic"
    proxy = model_cfg.proxy if model_cfg else None

    if provider == "libinfer":
        libinfer_url = (model_cfg.base_url if model_cfg else None) or os.environ.get(
            "LIBINFER_URL", "http://10.58.26.209:8101"
        )
        libinfer_key = (model_cfg.api_key if model_cfg else None) or os.environ.get("LIBINFER_KEY", "")
        return UnifiedClient(
            None,
            provider="libinfer",
            libinfer_url=libinfer_url,
            libinfer_key=libinfer_key,
        )

    if provider == "openai":
        import openai as _openai

        oai_kwargs: dict = {}
        if model_cfg and model_cfg.api_key:
            oai_kwargs["api_key"] = model_cfg.api_key
        if model_cfg and model_cfg.base_url:
            oai_kwargs["base_url"] = model_cfg.base_url
        if proxy:
            oai_kwargs["http_client"] = httpx.AsyncClient(proxy=proxy)

        raw = _openai.AsyncOpenAI(**oai_kwargs)
        return UnifiedClient(raw, provider="openai")

    # Default: Anthropic
    kwargs = _build_anthropic_kwargs(model_cfg)
    if proxy:
        kwargs["http_client"] = httpx.AsyncClient(proxy=proxy)
    raw = anthropic.AsyncAnthropic(**kwargs)
    return UnifiedClient(raw, provider="anthropic")
