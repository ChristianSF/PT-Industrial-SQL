"""LLM backends.

All API providers are reached through the OpenAI-compatible chat endpoint
(OpenAI, Google Gemini and Maritaca all expose one), so prompts and decoding
parameters are identical across providers.  Open-weight models run locally
with HuggingFace transformers (4-bit quantisation, greedy decoding).

Keys are read from environment variables (set them from Colab Secrets):
OPENAI_API_KEY, GEMINI_API_KEY, MARITACA_API_KEY.  Never write keys in code.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

PROVIDERS = {
    "openai":   dict(base_url=None, key_env="OPENAI_API_KEY"),
    "gemini":   dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/", key_env="GEMINI_API_KEY"),
    "maritaca": dict(base_url="https://chat.maritaca.ai/api", key_env="MARITACA_API_KEY"),
}

# name -> (backend, provider/model id, group, extra)
MODELS: Dict[str, dict] = {
    # Group A — proprietary APIs
    "gpt-4.1-mini":     dict(backend="api", provider="openai",   id="gpt-4.1-mini",     group="A"),
    # Gemini 2.5 Flash "thinks" by default and the thinking tokens count against
    # max_tokens; a larger budget avoids empty answers.
    "gemini-2.5-flash": dict(backend="api", provider="gemini",   id="gemini-2.5-flash", group="A", max_tokens=4096),
    # Group B — Maritaca AI (Portuguese-native APIs)
    # sabia-3 was deprecated by Maritaca (HTTP 404) during the revision runs.
    "sabia-3":          dict(backend="api", provider="maritaca", id="sabia-3",          group="B", deprecated=True),
    "sabia-3.1":        dict(backend="api", provider="maritaca", id="sabia-3.1",        group="B", deprecated=True),
    "sabia-4":          dict(backend="api", provider="maritaca", id="sabia-4",          group="B"),
    "sabiazinho-4":     dict(backend="api", provider="maritaca", id="sabiazinho-4",     group="B"),
    # Group C — open-weight, run locally
    "qwen2.5-7b":       dict(backend="hf", id="Qwen/Qwen2.5-7B-Instruct",                group="C-multi"),
    # Added in the revision to test whether a larger local model closes the gap to the
    # APIs.  ~9 GB in 4-bit: fits a 16 GB T4.
    "qwen2.5-14b":      dict(backend="hf", id="Qwen/Qwen2.5-14B-Instruct",               group="C-multi"),
    "r1-distill-7b":    dict(backend="hf", id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", group="C-multi", max_new_tokens=2048),
    "tucano2-3.7b":     dict(backend="hf", id="Polygl0t/Tucano2-qwen-3.7B-Instruct",     group="C-pt"),
    # Multilingual counterpart of Tucano2 (both start from Qwen3-4B-Base): isolates the
    # effect of Portuguese specialization at fixed base model and size.  Qwen3's hybrid
    # thinking mode is switched off so that it answers directly, like the other models.
    "qwen3-4b":         dict(backend="hf", id="Qwen/Qwen3-4B",                           group="C-multi",
                             chat_template_kwargs={"enable_thinking": False}),
    "cabrallama3-8b":   dict(backend="hf", id="botbotrobotics/CabraLlama3-8b",           group="C-pt"),
    # Boto-9B ignores the SQL-only instruction and loops on step-by-step prose until the
    # token limit (pilot: 7/7 questions hit 3x1024 tokens, ~5 min each on a T4).  384 new
    # tokens is >3x the longest gold SQL (251 chars) and above every correct answer of the
    # other models (max 238 tokens), so the cap cannot cut off a correct query.
    "boto-9b":          dict(backend="hf", id="lucianosb/boto-9B",                       group="C-pt", max_new_tokens=384),
}


class ModelUnavailable(RuntimeError):
    """Non-transient API failure (model deprecated/not found, bad key, no access).

    Raised immediately (no retries) and never turned into a scored row: the
    runner skips the model instead of writing thousands of zero-EX rows."""


_FATAL_STATUS = {401, 403, 404}
_FATAL_NAMES = {"NotFoundError", "AuthenticationError", "PermissionDeniedError"}


def _is_fatal(e: Exception) -> bool:
    if type(e).__name__ in _FATAL_NAMES or getattr(e, "status_code", None) in _FATAL_STATUS:
        return True
    # 429 because the quota/billing is exhausted is not transient (unlike a per-minute rate limit)
    msg = str(e).lower()
    return "exceeded your current quota" in msg or "insufficient_quota" in msg or "check your plan and billing" in msg or "spending cap" in msg


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class LLM:
    name: str

    def chat(self, messages: List[dict]) -> Completion:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        pass


class ApiLLM(LLM):
    def __init__(self, name: str, provider: str, model_id: str, max_tokens: int = 512,
                 max_attempts: int = 5):
        from openai import OpenAI
        p = PROVIDERS[provider]
        key = os.environ.get(p["key_env"], "")
        if not key:
            raise RuntimeError(f"{p['key_env']} is not set (Colab: Secrets -> {p['key_env']}).")
        self.client = OpenAI(api_key=key, base_url=p["base_url"]) if p["base_url"] else OpenAI(api_key=key)
        self.name, self.model_id, self.max_tokens, self.max_attempts = name, model_id, max_tokens, max_attempts

    def chat(self, messages: List[dict]) -> Completion:
        delay = 2.0
        for attempt in range(self.max_attempts):
            t0 = time.time()
            try:
                r = self.client.chat.completions.create(
                    model=self.model_id, messages=messages,
                    temperature=0.0, max_tokens=self.max_tokens)
                u = getattr(r, "usage", None)
                return Completion(r.choices[0].message.content or "",
                                  getattr(u, "prompt_tokens", 0) or 0,
                                  getattr(u, "completion_tokens", 0) or 0,
                                  (time.time() - t0) * 1000)
            except Exception as e:  # noqa: BLE001 — rate limits / transient errors
                if _is_fatal(e):
                    raise ModelUnavailable(f"{self.name}: {type(e).__name__}: {str(e)[:200]}") from e
                if attempt == self.max_attempts - 1:
                    # stop the model instead of scoring an infrastructure failure as a wrong answer;
                    # the run resumes from here next time
                    raise ModelUnavailable(f"{self.name}: gave up after {self.max_attempts} attempts: "
                                           f"{type(e).__name__}: {str(e)[:200]}") from e
                print(f"    [{self.name}] {type(e).__name__}: {str(e)[:120]} — retrying in {delay:.0f}s")
                time.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")

    def ping(self) -> None:
        """One tiny call before a model's run; raises ModelUnavailable if it is gone."""
        self.chat([{"role": "user", "content": "Responda apenas: ok"}])


class HfLLM(LLM):
    def __init__(self, name: str, model_id: str, max_new_tokens: int = 1024, load_in_4bit: bool = True,
                 chat_template_kwargs: Optional[dict] = None):
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.name, self.model_id, self.max_new_tokens = name, model_id, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16) if load_in_4bit else None
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", quantization_config=q,
            torch_dtype=torch.float16)
        self.model.eval()
        # Stop on every end-of-turn token the chat template may emit.  Some PT
        # fine-tunes (e.g. Tucano2) end turns with a token that is not in their
        # generation_config, so generation ran to max_new_tokens on every call.
        eos = set()
        for src in (self.tok.eos_token_id, getattr(self.model.generation_config, "eos_token_id", None)):
            if isinstance(src, int):
                eos.add(src)
            elif src:
                eos.update(int(x) for x in src)
        for t in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<end_of_turn>", "<|end|>", "<|endoftext|>", "</s>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                eos.add(i)
        self.eos_ids = sorted(eos)
        print(f"    [{name}] stop tokens: {[self.tok.convert_ids_to_tokens(i) for i in self.eos_ids]}")

    def chat(self, messages: List[dict]) -> Completion:
        import torch
        t0 = time.time()
        if getattr(self.tok, "chat_template", None):
            try:
                prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                      **self.chat_template_kwargs)
            except Exception as e:  # noqa: BLE001
                # Gemma-2-based models (e.g. Boto-9B) reject the system role: prepend the
                # system text to the first user turn, the standard workaround for Gemma.
                if "system" not in str(e).lower():
                    raise
                sys_txt = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
                rest = [dict(m) for m in messages if m["role"] != "system"]
                if rest and rest[0]["role"] == "user":
                    rest[0]["content"] = f"{sys_txt}\n\n{rest[0]['content']}"
                prompt = self.tok.apply_chat_template(rest, tokenize=False, add_generation_prompt=True,
                                                      **self.chat_template_kwargs)
        else:
            prompt = "\n\n".join(m["content"] for m in messages) + "\n\n"
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      eos_token_id=self.eos_ids or None,
                                      use_cache=True,  # some fine-tunes ship use_cache=false in config.json

                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        gen = out[0][inputs["input_ids"].shape[1]:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        return Completion(text, int(inputs["input_ids"].shape[1]), int(gen.shape[0]), (time.time() - t0) * 1000)

    def close(self) -> None:
        import gc
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class FunctionLLM(LLM):
    """Wraps a Python function — used for offline tests (oracle / noisy models)."""

    def __init__(self, name: str, fn):
        self.name, self.fn = name, fn

    def chat(self, messages: List[dict]) -> Completion:
        t0 = time.time()
        return Completion(self.fn(messages), 0, 0, (time.time() - t0) * 1000)


def load_llm(name: str, **overrides) -> LLM:
    cfg = {**MODELS[name], **overrides}
    if cfg["backend"] == "api":
        return ApiLLM(name, cfg["provider"], cfg["id"], max_tokens=cfg.get("max_tokens", 512))
    return HfLLM(name, cfg["id"], max_new_tokens=cfg.get("max_new_tokens", 1024),
                 chat_template_kwargs=cfg.get("chat_template_kwargs"))
