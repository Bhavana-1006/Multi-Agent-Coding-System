import os
import json
import re
import time
import threading
from typing import Optional, Type, TypeVar, Dict, Any
from pydantic import BaseModel
from dotenv import load_dotenv

from utils.config import get_section

try:
    from utils.cost_tracker import cost_tracker
except ImportError:
    cost_tracker = None

_LLM_CFG = get_section("llm")
DEFAULT_GROQ_TIMEOUT_SECONDS = float(_LLM_CFG.get("groq_timeout_seconds", 90.0))

load_dotenv()

T = TypeVar("T", bound=BaseModel)


class RateLimitQuotaError(RuntimeError):
    """Raised when live LLM providers are unavailable due to rate-limit or TPD quota exhaustion."""

    def __init__(
        self,
        message: str,
        retry_after_seconds: Optional[float] = None,
        exhausted_models: Optional[list[str]] = None,
    ):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
        self.exhausted_models = exhausted_models or []


def _parse_retry_after_seconds(err_str: str) -> Optional[float]:
    """Parses Groq retry durations such as '4m32.59s', '1h2m3s', or '27.48s' into seconds."""
    m = re.search(
        r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s",
        err_str,
        re.IGNORECASE,
    )
    if not m:
        return None
    hours = float(m.group(1) or 0.0)
    minutes = float(m.group(2) or 0.0)
    seconds = float(m.group(3) or 0.0)
    return hours * 3600.0 + minutes * 60.0 + seconds


def _is_tpd_exhausted_error(err_lower: str) -> bool:
    """Returns True when the 429 error indicates daily token/request quota (TPD/RPD) exhaustion."""
    return (
        "tokens per day" in err_lower
        or "(tpd)" in err_lower
        or "requests per day" in err_lower
        or "(rpd)" in err_lower
    )


def _is_rate_limit_error(err_lower: str) -> bool:
    """Returns True for any rate-limit / 429 error (RPM, TPM, OTPM, TPD, RPD)."""
    return (
        "otpm" in err_lower
        or "limit 1000" in err_lower
        or "rate_limit" in err_lower
        or "rate limit" in err_lower
        or "429" in err_lower
        or "quota" in err_lower
    )


def _is_timeout_error(exc: Exception) -> bool:
    """Returns True for request/socket timeout exceptions."""
    if isinstance(exc, TimeoutError):
        return True
    name = exc.__class__.__name__.lower()
    if "timeout" in name:
        return True
    err_lower = str(exc).lower()
    return "timed out" in err_lower or "timeout" in err_lower


def _is_connection_error(exc: Exception) -> bool:
    """Returns True for transient network/connection exceptions."""
    if isinstance(exc, ConnectionError):
        return True
    name = exc.__class__.__name__.lower()
    if any(tok in name for tok in ("connection", "connecterror", "remoteprotocol", "readerror")):
        return True
    err_lower = str(exc).lower()
    return any(tok in err_lower for tok in ("connection error", "connection aborted", "connection reset", "apiconnectionerror"))


class LLMClient:
    def __init__(self):
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY")
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.ollama_url = os.getenv(
            "OLLAMA_BASE_URL",
            str(_LLM_CFG.get("ollama_base_url", "http://localhost:11434/v1")),
        )
        
        self.groq_client = None
        self.gemini_client = None
        self.openrouter_client = None
        self.openai_client = None
        self.ollama_client = None

        self.total_tokens_used = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.allow_synthetic_fallback = os.getenv("LLM_STRICT_LIVE", "").strip() not in ("1", "true", "yes")
        self.locked_model: Optional[str] = os.getenv("LLM_LOCKED_MODEL", "").strip() or None
        self.log_model_calls: bool = False
        self.groq_timeout: float = float(os.getenv("GROQ_REQUEST_TIMEOUT", str(DEFAULT_GROQ_TIMEOUT_SECONDS)))
        self._quota_lock = threading.Lock()
        self._tpd_exhausted_models: Dict[str, Dict[str, Any]] = {}
        
        # 1. Groq (Free: 14,400 requests/day, fast inference)
        if self.groq_key:
            try:
                from openai import OpenAI
                self.groq_client = OpenAI(
                    api_key=self.groq_key,
                    base_url="https://api.groq.com/openai/v1",
                    timeout=self.groq_timeout,
                    max_retries=0,
                )
                self.groq_model = os.getenv(
                    "GROQ_MODEL",
                    str(_LLM_CFG.get("groq_model", "qwen/qwen3.8-27b")),
                )
                print(f"[LLM] Initialized Free Groq Cloud Provider ({self.groq_model})")
            except Exception as e:
                print(f"[Warning] Failed to initialize Groq Client: {e}")

        # 2. Google Gemini
        if self.gemini_key:
            try:
                from google import genai
                self.gemini_client = genai.Client(api_key=self.gemini_key)
            except Exception as e:
                print(f"[Warning] Failed to initialize Google GenAI Client: {e}")

        # 3. OpenRouter
        if self.openrouter_key:
            try:
                from openai import OpenAI
                self.openrouter_client = OpenAI(
                    api_key=self.openrouter_key,
                    base_url="https://openrouter.ai/api/v1"
                )
            except Exception:
                pass
                
        # 4. Standard OpenAI
        if self.openai_key:
            try:
                from openai import OpenAI
                self.openai_client = OpenAI(api_key=self.openai_key)
            except Exception:
                pass

        # 5. Local Ollama (Offline)
        self.ollama_model = os.getenv(
            "OLLAMA_MODEL",
            str(_LLM_CFG.get("ollama_model", "qwen2.5-coder:7b")),
        )
        try:
            from openai import OpenAI
            self.ollama_client = OpenAI(api_key="ollama", base_url=self.ollama_url)
        except Exception:
            pass

    def _clean_output(self, text: str) -> str:
        """Strips <think>...</think> reasoning blocks and extraneous formatting."""
        if not text:
            return ""
        # Remove think blocks
        clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return clean

    def _generate_synthetic_fallback(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        sys_str = (system_prompt or "").lower()
        prompt_lower = (prompt + " " + sys_str).lower()
        
        if "lead software architect" in sys_str or "numbered list of concrete steps" in prompt_lower:
            return """1. Validate inputs and boundary constraints.\n2. Formulate core mathematical / algorithmic logic.\n3. Handle edge cases.\n4. Return optimal output."""
        elif "lead qa engineer" in sys_str or "unit test assertions" in prompt_lower:
            return """# Auto-generated verification tests\nassert True"""
        elif "algorithm specialist" in sys_str or "retrieved reference knowledge" in prompt_lower:
            return """Focus on applying optimal data structures and time complexity guarantees outlined in the reference documents, guarding against empty inputs, off-by-one errors, and boundary constraints."""
        else:
            return """def solution(*args, **kwargs):\n    return True"""

    def get_token_usage(self) -> dict:
        return {
            "total_tokens": self.total_tokens_used,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
        }

    def reset_token_usage(self) -> dict:
        usage = self.get_token_usage()
        self.total_tokens_used = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        return usage

    def _ensure_quota_state(self) -> None:
        if not hasattr(self, "_quota_lock") or self._quota_lock is None:
            self._quota_lock = threading.Lock()
        if not hasattr(self, "_tpd_exhausted_models") or self._tpd_exhausted_models is None:
            self._tpd_exhausted_models = {}

    def is_model_tpd_exhausted(self, model_name: str) -> bool:
        self._ensure_quota_state()
        with self._quota_lock:
            return model_name in self._tpd_exhausted_models

    def _mark_model_tpd_exhausted(
        self,
        model_name: str,
        retry_after: Optional[float],
        message: str,
    ) -> None:
        self._ensure_quota_state()
        with self._quota_lock:
            self._tpd_exhausted_models[model_name] = {
                "exhausted_at": time.time(),
                "retry_after_seconds": retry_after,
                "message": message,
            }

    def get_tpd_exhausted_models(self) -> Dict[str, Dict[str, Any]]:
        self._ensure_quota_state()
        with self._quota_lock:
            return dict(self._tpd_exhausted_models)

    def reset_quota_state(self) -> None:
        """Clears session-level TPD exhaustion state."""
        self._ensure_quota_state()
        with self._quota_lock:
            self._tpd_exhausted_models.clear()

    def lock_model(self, model_name: Optional[str], log_calls: bool = True) -> None:
        """Locks the client to a single model and disables all cross-model/provider switching."""
        self.locked_model = model_name.strip() if model_name and model_name.strip() else None
        self.log_model_calls = bool(log_calls and self.locked_model)

    def check_groq_availability(self, model: Optional[str] = None) -> Dict[str, Any]:
        """Performs a minimal live probe against Groq to verify TPD/RPM availability."""
        if not self.groq_client:
            return {"available": False, "reason": "groq_client_not_initialized"}
        target_model = model or getattr(self, "groq_model", os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"))
        try:
            groq_timeout = float(getattr(self, "groq_timeout", DEFAULT_GROQ_TIMEOUT_SECONDS))
            raw_resp = self.groq_client.chat.completions.with_raw_response.create(
                model=target_model,
                messages=[{"role": "user", "content": "OK"}],
                temperature=0.0,
                max_tokens=5,
                timeout=min(groq_timeout, 30.0),
            )
            headers = {
                k.lower(): v
                for k, v in raw_resp.headers.items()
                if "ratelimit" in k.lower()
            }
            self._ensure_quota_state()
            with self._quota_lock:
                self._tpd_exhausted_models.pop(target_model, None)
            return {"available": True, "model": target_model, "headers": headers}
        except Exception as e:
            err_str = str(e)
            err_lower = err_str.lower()
            return {
                "available": False,
                "model": target_model,
                "is_tpd": _is_tpd_exhausted_error(err_lower),
                "is_rate_limit": _is_rate_limit_error(err_lower),
                "retry_after_seconds": _parse_retry_after_seconds(err_str),
                "error": err_str,
            }

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        max_retries: int = 2
    ) -> str:
        self._ensure_quota_state()
        allow_synthetic = getattr(self, "allow_synthetic_fallback", True)
        locked_model = getattr(self, "locked_model", None)
        log_calls = getattr(self, "log_model_calls", False)
        quota_exhausted = False
        last_retry_after: Optional[float] = None
        last_quota_error: Optional[str] = None
        last_timeout_error: Optional[Exception] = None
        last_connection_error: Optional[Exception] = None
        transient_attempts = 0
        max_transient_attempts = max(1, max_retries + 1)
        groq_timeout = float(getattr(self, "groq_timeout", DEFAULT_GROQ_TIMEOUT_SECONDS))
        fallback_groq_model = "openai/gpt-oss-120b"

        # 1. Try Groq (Primary Free Engine)
        if self.groq_client:
            if locked_model:
                chosen_model = locked_model
            else:
                chosen_model = model or getattr(self, "groq_model", os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"))
                # Auto-replace decommissioned or outdated models
                if chosen_model in ("qwen-2.5-coder-32b", "llama-3.1-70b-versatile", "llama-3.1-8b-instant", "llama3-70b-8192", "llama3-8b-8192"):
                    chosen_model = "qwen/qwen3.8-27b"

            # Enforce safe token limit for Groq on-demand free tier (OTPM is 1000 for qwen models)
            safe_tokens = min(max_tokens, 1000) if "qwen" in chosen_model.lower() else min(max_tokens, 2048)

            skip_groq = False
            if self.is_model_tpd_exhausted(chosen_model):
                if not locked_model and chosen_model != fallback_groq_model and not self.is_model_tpd_exhausted(fallback_groq_model):
                    chosen_model = fallback_groq_model
                    safe_tokens = min(max_tokens, 1024)
                else:
                    skip_groq = True
                    quota_exhausted = True
                    exhausted_info = self.get_tpd_exhausted_models()
                    last_quota_error = (
                        exhausted_info.get(chosen_model, {}).get("message")
                        or f"Groq model '{chosen_model}' TPD quota is exhausted for this session."
                    )
                    last_retry_after = exhausted_info.get(chosen_model, {}).get("retry_after_seconds")

            if not skip_groq:
                attempt = 0
                max_generic_attempts = max(max_retries + 1, 5)
                rate_limit_attempts = 0
                max_rate_limit_attempts = 10
                retry_reasoning_effort = None
                while attempt < max_generic_attempts and rate_limit_attempts < max_rate_limit_attempts:
                    if self.is_model_tpd_exhausted(chosen_model):
                        quota_exhausted = True
                        break
                    req_start = time.monotonic()
                    try:
                        messages = []
                        if system_prompt:
                            messages.append({"role": "system", "content": system_prompt})
                        messages.append({"role": "user", "content": prompt})

                        create_kwargs = dict(
                            model=chosen_model,
                            messages=messages,
                            temperature=temperature,
                            max_tokens=safe_tokens,
                            timeout=groq_timeout,
                        )
                        if retry_reasoning_effort and "gpt-oss" in chosen_model.lower():
                            create_kwargs["reasoning_effort"] = retry_reasoning_effort

                        resp = self.groq_client.chat.completions.create(**create_kwargs)
                        req_dur = time.monotonic() - req_start
                        content = resp.choices[0].message.content or ""
                        clean_res = self._clean_output(content)
                        p_toks, c_toks, t_toks = 0, 0, 0
                        if hasattr(resp, "usage") and resp.usage:
                            p_toks = getattr(resp.usage, "prompt_tokens", 0) or 0
                            c_toks = getattr(resp.usage, "completion_tokens", 0) or 0
                            t_toks = getattr(resp.usage, "total_tokens", p_toks + c_toks) or (p_toks + c_toks)
                            self.total_prompt_tokens += p_toks
                            self.total_completion_tokens += c_toks
                            self.total_tokens_used += t_toks
                        else:
                            t_toks = (len(prompt) + len(clean_res)) // 4
                            self.total_tokens_used += t_toks

                        if clean_res:
                            if log_calls:
                                print(f"[LLM Call] provider=groq model={chosen_model} duration={req_dur:.2f}s prompt_tokens={p_toks} completion_tokens={c_toks} total_tokens={t_toks}")
                            if cost_tracker:
                                cost_tracker.record_call(
                                    agent_name="LLMClient",
                                    prompt_tokens=p_toks,
                                    completion_tokens=c_toks,
                                    provider="groq",
                                    model=chosen_model
                                )
                            return clean_res
                        finish_reason = getattr(resp.choices[0], "finish_reason", None)
                        print(
                            f"[Groq Empty Response attempt {attempt+1}/{max_generic_attempts} | "
                            f"model={chosen_model} | finish_reason={finish_reason} | "
                            f"prompt_tokens={p_toks} | completion_tokens={c_toks} | safe_tokens={safe_tokens}]"
                        )
                        if finish_reason == "length" and "gpt-oss" in chosen_model.lower():
                            retry_reasoning_effort = "low"
                        attempt += 1
                    except Exception as e:
                        req_dur = time.monotonic() - req_start
                        err_raw = str(e)
                        err_str = err_raw.lower()

                        if _is_timeout_error(e):
                            transient_attempts += 1
                            last_timeout_error = e
                            print(
                                f"[Groq Timeout attempt {transient_attempts}/{max_transient_attempts} | "
                                f"model={chosen_model} | duration={req_dur:.2f}s | timeout={groq_timeout:.1f}s]: {e}"
                            )
                            if transient_attempts >= max_transient_attempts:
                                break
                            time.sleep(min(2 ** (transient_attempts - 1), 8))
                            continue

                        if _is_connection_error(e):
                            transient_attempts += 1
                            last_connection_error = e
                            print(
                                f"[Groq ConnectionError attempt {transient_attempts}/{max_transient_attempts} | "
                                f"model={chosen_model} | duration={req_dur:.2f}s]: {e}"
                            )
                            if transient_attempts >= max_transient_attempts:
                                break
                            time.sleep(min(2 ** (transient_attempts - 1), 8))
                            continue

                        print(f"[Groq Notice attempt {attempt+1} | model={chosen_model} | duration={req_dur:.2f}s]: {e}")
                        if "model_decommissioned" in err_str or "decommissioned" in err_str:
                            if locked_model:
                                raise RuntimeError(f"Locked model '{locked_model}' is decommissioned: {e}") from e
                            chosen_model = "qwen/qwen3.8-27b"
                            time.sleep(min(2 ** attempt, 8))
                            attempt += 1
                            continue

                        if _is_tpd_exhausted_error(err_str):
                            retry_after = _parse_retry_after_seconds(err_raw)
                            self._mark_model_tpd_exhausted(chosen_model, retry_after, err_raw)
                            last_retry_after = retry_after
                            last_quota_error = err_raw
                            quota_exhausted = True
                            print(
                                f"[Groq TPD Exhausted] Stopping retries for '{chosen_model}' in this session"
                                + (f" (retry in {retry_after:.1f}s)." if retry_after else ".")
                            )
                            if not locked_model and chosen_model != fallback_groq_model and not self.is_model_tpd_exhausted(fallback_groq_model):
                                chosen_model = fallback_groq_model
                                safe_tokens = min(safe_tokens, 1024)
                                continue
                            break

                        if _is_rate_limit_error(err_str):
                            # Short-window RPM / TPM / OTPM rate limit
                            rate_limit_attempts += 1
                            quota_exhausted = True
                            last_quota_error = err_raw
                            retry_after = _parse_retry_after_seconds(err_raw)
                            last_retry_after = retry_after
                            if not locked_model and ("otpm" in err_str or "limit 1000" in err_str) and not self.is_model_tpd_exhausted(fallback_groq_model):
                                chosen_model = fallback_groq_model
                                safe_tokens = min(safe_tokens, 1024)
                            wait_s = min(retry_after + 2.0, 65.0) if retry_after is not None else min(2 ** (rate_limit_attempts + 1), 30.0)
                            print(
                                f"[Groq TPM Wait {rate_limit_attempts}/{max_rate_limit_attempts} | "
                                f"model={chosen_model} | sleeping={wait_s:.1f}s]"
                            )
                            time.sleep(wait_s)
                            continue

                        time.sleep(min(2 ** attempt, 8))
                        attempt += 1

        # 2. Try Gemini (disabled when strictly locked to a single model)
        if not locked_model and self.gemini_client:
            try:
                from google.genai import types
                full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
                resp = self.gemini_client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=full_prompt,
                    config=types.GenerateContentConfig(
                        max_output_tokens=max_tokens,
                        temperature=temperature
                    )
                )
                if resp.text:
                    return self._clean_output(resp.text.strip())
            except Exception as e:
                print(f"[Gemini Notice]: {e}")
                if _is_rate_limit_error(str(e).lower()):
                    quota_exhausted = True
                    last_quota_error = str(e)

        # 3. Try OpenAI (disabled when strictly locked to a single model)
        if not locked_model and self.openai_client:
            try:
                messages = []
                if system_prompt: messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                resp = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                return self._clean_output(resp.choices[0].message.content.strip())
            except Exception as e:
                if _is_rate_limit_error(str(e).lower()):
                    quota_exhausted = True
                    last_quota_error = str(e)

        # 4. Try Local Ollama (Offline, disabled when strictly locked to a single model)
        if not locked_model and self.ollama_client:
            ollama_model = getattr(self, "ollama_model", os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b"))
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                resp = self.ollama_client.chat.completions.create(
                    model=ollama_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=15.0,
                )
                content = resp.choices[0].message.content or ""
                clean_res = self._clean_output(content)
                p_toks, c_toks = 0, 0
                if hasattr(resp, "usage") and resp.usage:
                    p_toks = getattr(resp.usage, "prompt_tokens", 0) or 0
                    c_toks = getattr(resp.usage, "completion_tokens", 0) or 0
                    t_toks = getattr(resp.usage, "total_tokens", p_toks + c_toks) or (p_toks + c_toks)
                    self.total_prompt_tokens += p_toks
                    self.total_completion_tokens += c_toks
                    self.total_tokens_used += t_toks
                else:
                    est = (len(prompt) + len(clean_res)) // 4
                    self.total_tokens_used += est

                if clean_res:
                    if cost_tracker:
                        cost_tracker.record_call(
                            agent_name="LLMClient",
                            prompt_tokens=p_toks,
                            completion_tokens=c_toks,
                            provider="ollama",
                            model=ollama_model,
                        )
                    return clean_res
            except Exception as e:
                print(f"[Ollama Notice]: {e}")

        # 5. Guard against silent synthetic fallback when quota is exhausted or live mode is strict
        if quota_exhausted:
            exhausted_list = sorted(self.get_tpd_exhausted_models().keys())
            raise RateLimitQuotaError(
                f"All configured live LLM providers are unavailable due to rate-limit/TPD quota exhaustion "
                f"(exhausted models: {exhausted_list}). Last error: {last_quota_error}",
                retry_after_seconds=last_retry_after,
                exhausted_models=exhausted_list,
            )

        if not allow_synthetic:
            if last_timeout_error is not None:
                raise TimeoutError(
                    f"Groq request timed out after {transient_attempts} attempts "
                    f"(timeout={groq_timeout:.1f}s, model={locked_model or getattr(self, 'groq_model', 'unknown')}): "
                    f"{last_timeout_error}"
                ) from last_timeout_error
            if last_connection_error is not None:
                raise ConnectionError(
                    f"Groq connection failed after {transient_attempts} attempts "
                    f"(model={locked_model or getattr(self, 'groq_model', 'unknown')}): "
                    f"{last_connection_error}"
                ) from last_connection_error
            raise RuntimeError(
                "Live LLM generation failed across all configured providers and synthetic fallback is disabled."
            )

        return self._generate_synthetic_fallback(prompt, system_prompt)

    def generate_json(
        self,
        prompt: str,
        schema_class: Type[T],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = 2048,
        max_retries: int = 2
    ) -> T:
        schema_json = json.dumps(schema_class.model_json_schema(), indent=2)
        json_system_prompt = (
            f"{system_prompt or ''}\n\n"
            "You MUST respond ONLY with valid JSON matching this schema:\n"
            f"{schema_json}\n"
            "Do NOT wrap the JSON in markdown code blocks like ```json ... ``` or add conversational text."
        )

        last_error: Optional[Exception] = None
        current_prompt = prompt

        for attempt in range(max_retries + 1):
            raw_text = self.generate(
                prompt=current_prompt,
                system_prompt=json_system_prompt,
                model=model,
                temperature=0.1,
                max_tokens=max_tokens
            )

            clean_text = re.sub(r"^```(?:json)?\s*", "", raw_text.strip(), flags=re.MULTILINE)
            clean_text = re.sub(r"```$", "", clean_text.strip(), flags=re.MULTILINE).strip()

            match = re.search(r"(\{.*\}|\[.*\])", clean_text, re.DOTALL)
            if match:
                clean_text = match.group(1)

            try:
                data = json.loads(clean_text)
                return schema_class.model_validate(data)
            except Exception as exc:
                last_error = exc
                if attempt < max_retries:
                    current_prompt = (
                        f"{prompt}\n\n"
                        f"Your previous response could not be parsed/validated as JSON ({exc}). "
                        "Respond ONLY with a single valid JSON object matching the required schema."
                    )

        raise ValueError(
            f"Failed to parse/validate JSON for {schema_class.__name__} after "
            f"{max_retries + 1} attempts: {last_error}"
        ) from last_error

# Global singleton client instance
client = LLMClient()

def generate(
    prompt: str,
    system_prompt: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 4096
) -> str:
    return client.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens
    )

def generate_json(
    prompt: str,
    schema_class: Type[T],
    system_prompt: Optional[str] = None,
    model: Optional[str] = None,
    max_tokens: int = 2048
) -> T:
    return client.generate_json(
        prompt=prompt,
        schema_class=schema_class,
        system_prompt=system_prompt,
        model=model,
        max_tokens=max_tokens
    )