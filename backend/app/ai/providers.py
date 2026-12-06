"""Model provider abstraction for TARK Studio supporting Groq, Gemini, and Ollama."""

import asyncio
import json
import logging
import re
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional
from groq import AsyncGroq, BadRequestError, RateLimitError
import ollama

from app.config import settings
from app.ai.rate_limiter import groq_rate_limiter, parse_reset_time_seconds

logger = logging.getLogger(__name__)

SUPPORTED_MODELS = [
    # Groq (Cloud Fast Inference)
    {"id": "openai/gpt-oss-120b", "name": "GPT-OSS 120B (Groq)", "provider": "groq", "description": "High capability open-weight reasoning model hosted on Groq LPU."},
    {"id": "openai/gpt-oss-20b", "name": "GPT-OSS 20B (Groq Fast)", "provider": "groq", "description": "Fast low-latency completion model on Groq."},
    {"id": "qwen/qwen3.8-27b", "name": "Qwen 3.8 27B (Groq)", "provider": "groq", "description": "Multilingual reasoning model on Groq."},
    {"id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B (Groq)", "provider": "groq", "description": "Meta Llama 3.3 versatile 70B on Groq."},

    # Ollama (Local Sovereign Engine - RTX 3050 CUDA)
    {"id": "llama3.2", "name": "Llama 3.2 (Local RTX 3050)", "provider": "ollama", "description": "Ultra-fast 3B local model running on RTX 3050 GPU."},
    {"id": "qwen2.5", "name": "Qwen 2.5 (Local RTX 3050)", "provider": "ollama", "description": "High-accuracy 3B local reasoning on RTX 3050 GPU."},
]


def resolve_provider(model: str) -> str:
    """Resolve provider ('groq' | 'gemini' | 'ollama') from model ID."""
    for item in SUPPORTED_MODELS:
        if item["id"] == model:
            return item["provider"]
    if "gemini" in model.lower():
        return "gemini"
    if "ollama" in model.lower() or model in ["llama3.2", "qwen2.5", "mistral"]:
        return "ollama"
    return "groq"


def get_groq_client() -> AsyncGroq:
    """Instantiate AsyncGroq client using environment-configured key with max_retries=0.
    
    Disables hidden internal SDK retry sleeps so rate-limit pauses are explicitly managed.
    """
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not configured in environment.")
    return AsyncGroq(api_key=settings.groq_api_key, max_retries=0)


def get_ollama_client() -> ollama.AsyncClient:
    """Instantiate Ollama AsyncClient using configured base URL."""
    return ollama.AsyncClient(host=settings.ollama_base_url)


async def stream_groq(
    model: str,
    messages: List[dict],
    temperature: float,
    writer: Optional[Callable] = None,
    estimated_prompt_tokens: int = 1500,
    request=None,
) -> AsyncGenerator[str, None]:
    """Stream token chunks from Groq with explicit TPM budget tracking and 429 retry handling."""
    client = get_groq_client()
    formatted = [{"role": m["role"], "content": m["content"]} for m in messages]

    def notify_rate_limit(payload: dict):
        if writer:
            writer({"type": "rate_limit", "data": payload})

    # Respect any active shared cooldown broadcast by another worker (0ms when clear or Redis off)
    await groq_rate_limiter.wait_for_shared_cooldown(on_status=notify_rate_limit, request=request)

    max_attempts = 3
    active_model = model
    active_messages = list(formatted)
    yielded_any = False

    for attempt in range(1, max_attempts + 1):
        if request and await request.is_disconnected():
            logger.info("Client disconnected before sending request to Groq.")
            raise asyncio.CancelledError()

        response_stream = None
        try:
            response_stream = await client.chat.completions.create(
                model=active_model,
                messages=active_messages,
                temperature=temperature,
                stream=True,
            )
            # Live header extraction from httpx.Response attached to AsyncStream
            if hasattr(response_stream, "response") and hasattr(response_stream.response, "headers"):
                groq_rate_limiter.update_from_headers(response_stream.response.headers)

            async for chunk in response_stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yielded_any = True
                    yield chunk.choices[0].delta.content
            return

        except BadRequestError as bre:
            err_lower = str(bre).lower()
            is_tool_bleed = (
                "tool choice is none" in err_lower
                or "called a tool" in err_lower
                or "tool_use_failed" in err_lower
            )
            if is_tool_bleed and not yielded_any and attempt < max_attempts:
                logger.warning(
                    f"Groq model '{active_model}' attempted an unconfigured tool call on attempt {attempt}; "
                    "retrying with plain-text guardrail / non-tool fallback."
                )
                active_messages = [
                    {
                        "role": "system",
                        "content": "IMPORTANT: You have NO tools or functions. Answer directly in plain prose or markdown without any tool calls.",
                    },
                    *active_messages,
                ]
                if "gpt-oss" in active_model.lower():
                    active_model = "qwen/qwen3.8-27b"
                continue
            raise

        except RateLimitError as rle:
            logger.warning(f"Groq RateLimitError on attempt {attempt}: {rle}")
            err_str = str(rle)

            # Check if this is a daily token limit (TPD) rather than per-minute limit (TPM)
            if "tokens per day" in err_str.lower() or "(tpd)" in err_str.lower():
                m_time = re.search(r"try again in ([^\.]+)", err_str)
                reset_hint = f" (resets in {m_time.group(1)})" if m_time else ""
                err_msg = f"Groq free daily token allowance (200,000 TPD) reached{reset_hint}. Please try again later or switch models."
                if writer:
                    writer({"type": "error", "data": {"error": err_msg}})
                raise RuntimeError(err_msg)

            # Normal TPM rate limit: extract real retry time or default to 1.5s
            retry_after = 1.5
            if hasattr(rle, "response") and rle.response and hasattr(rle.response, "headers"):
                raw_ra = rle.response.headers.get("retry-after")
                if raw_ra:
                    try:
                        retry_after = float(raw_ra)
                    except ValueError:
                        retry_after = parse_reset_time_seconds(raw_ra)
                groq_rate_limiter.update_from_headers(rle.response.headers)
            else:
                m = re.search(r"try again in ([\d\.]+)s", err_str)
                if m:
                    retry_after = float(m.group(1))

            # Cap TPM retry wait to at most 10 seconds to avoid long hangs
            retry_after = min(10.0, max(0.5, retry_after))
            groq_rate_limiter.record_cooldown(retry_after)

            if attempt == max_attempts:
                if writer:
                    writer({"type": "error", "data": {"error": f"Groq rate limit exceeded after {max_attempts} attempts: {rle}"}})
                raise

            logger.info(f"Explicitly handling Groq TPM 429: waiting {round(retry_after, 1)}s before attempt {attempt + 1}...")
            remaining_ra = retry_after
            while remaining_ra > 0:
                if request and await request.is_disconnected():
                    raise asyncio.CancelledError()
                notify_rate_limit({
                    "status": "rate_limited",
                    "reason": f"Groq rate limit reached. Retrying in {round(remaining_ra, 1)}s...",
                    "wait_sec": round(remaining_ra, 1),
                    "retry_after_sec": round(retry_after, 1),
                    "remaining_tokens": 0,
                    "limit_tokens": groq_rate_limiter.limit_tokens,
                })
                sleep_chunk = min(0.5, remaining_ra)
                await asyncio.sleep(sleep_chunk)
                remaining_ra -= sleep_chunk

            notify_rate_limit({"status": "ready", "reason": "Retrying request now", "wait_sec": 0.0})

        finally:
            if response_stream is not None:
                try:
                    await response_stream.close()
                except Exception:
                    pass


async def stream_gemini(
    model: str,
    messages: List[dict],
    temperature: float,
) -> AsyncGenerator[str, None]:
    """Stream token chunks from Google Gemini."""
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is not configured in environment.")

    from google import genai
    client = genai.Client(api_key=settings.gemini_api_key)

    contents = []
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})

    response_stream = await client.aio.models.generate_content_stream(
        model=model,
        contents=contents,
        config={"temperature": temperature},
    )

    async for chunk in response_stream:
        if chunk.text:
            yield chunk.text


async def stream_ollama(
    model: str,
    messages: List[dict],
    temperature: float,
    num_ctx: Optional[int] = None,
    estimated_prompt_tokens: Optional[int] = None,
) -> AsyncGenerator[str, None]:
    """Stream token chunks from local Ollama instance with dynamic context window & full GPU acceleration."""
    client = get_ollama_client()
    formatted = [{"role": m["role"], "content": m["content"]} for m in messages]

    # Dynamic context window: ensure Ollama never truncates RAG candidate excerpts, even if num_ctx is explicitly passed
    needed_ctx = (estimated_prompt_tokens or 0) + 1536
    base_limit = num_ctx if num_ctx is not None else settings.ollama_num_ctx
    effective_num_ctx = max(base_limit, min(16384, needed_ctx))

    options = {
        "temperature": temperature,
        "num_ctx": effective_num_ctx,
        "num_gpu": settings.ollama_num_gpu,
        "top_p": 0.9,
    }

    response_stream = await client.chat(
        model=model,
        messages=formatted,
        options=options,
        keep_alive=settings.ollama_keep_alive,
        stream=True,
    )

    async for chunk in response_stream:
        if "message" in chunk and "content" in chunk["message"]:
            yield chunk["message"]["content"]


async def get_model_stream(
    model: str,
    messages: List[dict],
    temperature: float = 0.7,
    provider: Optional[str] = None,
    writer: Optional[Callable] = None,
    estimated_prompt_tokens: int = 1500,
    request=None,
) -> AsyncGenerator[str, None]:
    """Unified dispatcher streaming token chunks from the selected provider."""
    resolved = provider or resolve_provider(model)

    if resolved == "groq":
        async for delta in stream_groq(
            model=model,
            messages=messages,
            temperature=temperature,
            writer=writer,
            estimated_prompt_tokens=estimated_prompt_tokens,
            request=request,
        ):
            yield delta
    elif resolved == "gemini":
        async for delta in stream_gemini(model=model, messages=messages, temperature=temperature):
            yield delta
    elif resolved == "ollama":
        async for delta in stream_ollama(
            model=model,
            messages=messages,
            temperature=temperature,
            estimated_prompt_tokens=estimated_prompt_tokens,
        ):
            yield delta
    else:
        raise ValueError(f"Unsupported model provider: '{resolved}' for model '{model}'")


async def complete_with_tools(
    model: str,
    messages: List[dict],
    tools: List[Dict[str, Any]],
    temperature: float = 0.1,
    provider: Optional[str] = None,
    writer: Optional[Callable] = None,
    timeout_sec: float = 12.0,
) -> Dict[str, Any]:
    """Run a single non-streaming tool-planning step across Groq (with resilient model fallback).

    Returns `{"content": str, "tool_calls": [{"id": str, "name": str, "arguments": dict}]}`.
    """
    resolved = provider or resolve_provider(model)
    if resolved != "groq":
        # Non-Groq cloud tool planning gracefully falls back to configured Groq tool model if available.
        if settings.groq_api_key:
            model = "llama-3.3-70b-versatile"
        else:
            return {"content": "", "tool_calls": []}

    client = get_groq_client()

    def notify_rate_limit(payload: dict):
        if writer:
            writer({"type": "rate_limit", "data": payload})

    await groq_rate_limiter.wait_for_shared_cooldown(on_status=notify_rate_limit)

    candidate_models = [model]
    for fallback_model in ("llama-3.3-70b-versatile", "qwen/qwen3.8-27b"):
        if fallback_model not in candidate_models:
            candidate_models.append(fallback_model)

    last_exc: Optional[Exception] = None
    for active_model in candidate_models[:2]:
        try:
            completion = await client.chat.completions.create(
                model=active_model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=700,
                timeout=timeout_sec,
            )
            if hasattr(completion, "response") and hasattr(completion.response, "headers"):
                groq_rate_limiter.update_from_headers(completion.response.headers)

            msg = completion.choices[0].message
            parsed_calls: List[Dict[str, Any]] = []
            for tc in getattr(msg, "tool_calls", None) or []:
                raw_args = getattr(tc.function, "arguments", "{}") or "{}"
                try:
                    args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    args_dict = {}
                parsed_calls.append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": args_dict if isinstance(args_dict, dict) else {},
                })
            return {"content": (msg.content or "").strip(), "tool_calls": parsed_calls}
        except BadRequestError as exc:
            last_exc = exc
            logger.warning(f"Tool-calling BadRequestError on '{active_model}', trying resilient fallback: {exc}")
            continue
        except RateLimitError as rle:
            last_exc = rle
            groq_rate_limiter.record_cooldown(2.0)
            continue
        except Exception as exc:
            last_exc = exc
            break

    if last_exc:
        logger.warning(f"Tool planning fallback exited without tool calls: {last_exc}")
    return {"content": "", "tool_calls": []}
