"""Unified multi-backend LLM client untuk B0–B6 (Ollama lokal, HuggingFace + PEFT LoRA, OpenAI-compatible API, & Mock)."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import requests
import yaml

from src.rag.schemas import UsageStats


LOGGER = logging.getLogger("pkb_jatim.llm_client")


def estimate_tokens_simple(text: str) -> int:
    """Estimasi konservatif token BPE Qwen2.5 untuk teks hukum Indonesia (~2.0 token/kata)."""
    words = text.split()
    return max(1, int(round(len(words) * 2.0))) if words else 0


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Ekstrak objek JSON valid dari teks keluaran LLM (mendukung markdown code block)."""
    text = (raw_text or "").strip()
    if not text:
        return None
    # Hapus fence ```json ... ```
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    # Cari kurung kurawal terluar
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


class LLMClient:
    """Loader & invoker base LLM tunggal untuk B0–B5 (+ adapter LoRA opsional untuk B5/A4)."""

    def __init__(
        self,
        config_path: Path | str = "configs/base_model.yaml",
        backend_override: str | None = None,
        model_override: str | None = None,
        lora_adapter_path: str | None = None,
        seed_override: int | None = None,
    ) -> None:
        cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        self.backend = (backend_override or os.getenv("LLM_BACKEND") or cfg.get("backend", "ollama")).lower()
        self.model_name = model_override or cfg.get("model_name", "Qwen/Qwen2.5-1.5B-Instruct")
        self.ollama_model = cfg.get("ollama_model", "qwen2.5:1.5b")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL") or cfg.get("ollama_base_url", "http://localhost:11434/v1")
        self.api_base_url = os.getenv("LLM_BASE_URL") or cfg.get("api_base_url", "")
        self.api_key_env = cfg.get("api_key_env", "OPENAI_API_KEY")
        self.temperature = float(cfg.get("temperature", 0.0))
        self.top_p = float(cfg.get("top_p", 1.0))
        self.max_tokens = int(cfg.get("max_tokens", 512))
        self.seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
        self.timeout_seconds = int(cfg.get("timeout_seconds", 120))
        self.cost_in = float(cfg.get("cost_per_1k_input_usd", 0.0))
        self.cost_out = float(cfg.get("cost_per_1k_output_usd", 0.0))
        self.lora_adapter_path = lora_adapter_path

        self._hf_model = None
        self._hf_tokenizer = None
        self._active_model_label = self.ollama_model if self.backend == "ollama" else self.model_name
        if self.lora_adapter_path:
            self._active_model_label = f"{self.model_name}+lora({Path(self.lora_adapter_path).name})"

    def _compute_cost(self, in_tok: int, out_tok: int) -> float:
        return round((in_tok / 1000.0) * self.cost_in + (out_tok / 1000.0) * self.cost_out, 6)

    def _ensure_hf_loaded(self) -> None:
        if self._hf_model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        LOGGER.info("Memuat HuggingFace model %s pada %s ...", self.model_name, device)
        self._hf_tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if self._hf_tokenizer.pad_token is None:
            self._hf_tokenizer.pad_token = self._hf_tokenizer.eos_token

        load_kwargs: dict[str, Any] = {"trust_remote_code": True}
        if device == "cuda":
            # Native float16 untuk inferensi model compact 1.5B (~3.1 GB VRAM, 6x-10x lebih cepat dari 4-bit di T4)
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["torch_dtype"] = torch.float32

        base = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs)
        if self.lora_adapter_path and Path(self.lora_adapter_path).exists():
            from peft import PeftModel

            LOGGER.info("Memasang & merge adapter LoRA dari %s ...", self.lora_adapter_path)
            base = PeftModel.from_pretrained(base, self.lora_adapter_path)
            try:
                base = base.merge_and_unload()
            except Exception as exc:
                LOGGER.warning("merge_and_unload dilewati (%s); lanjut dengan PEFT wrapper.", exc)
        elif self.lora_adapter_path:
            LOGGER.warning("Adapter LoRA tidak ditemukan di %s; menggunakan base model.", self.lora_adapter_path)

        base.eval()
        self._hf_model = base

    def _generate_ollama_native(
        self,
        prompt: str,
        system_prompt: str | None,
        expect_json: bool = False,
    ) -> tuple[str, UsageStats]:
        """Panggil endpoint native Ollama /api/chat agar repeat_penalty, repeat_last_n, & num_ctx benar-benar aktif."""
        t0 = time.perf_counter()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        native_base = self.ollama_base_url.replace("/v1", "").rstrip("/")
        url = f"{native_base}/api/chat"
        payload: dict[str, Any] = {
            "model": self.ollama_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.1 if self.temperature == 0.0 else self.temperature,
                "top_p": 0.9,
                "repeat_penalty": 1.28,
                "repeat_last_n": 128,
                "num_predict": min(self.max_tokens, 260),
                "num_ctx": 2560,
                "seed": self.seed,
            },
        }
        if expect_json:
            payload["format"] = "json"

        resp = requests.post(url, json=payload, timeout=self.timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        text = ((data.get("message") or {}).get("content") or "").strip()
        in_tok = int(data.get("prompt_eval_count") or estimate_tokens_simple(prompt))
        out_tok = int(data.get("eval_count") or estimate_tokens_simple(text))
        latency = (time.perf_counter() - t0) * 1000.0
        return text, UsageStats(
            model_name=self._active_model_label,
            backend="ollama",
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_ms=round(latency, 2),
            estimated_cost_usd=0.0,
        )

    def _generate_openai_style(
        self,
        base_url: str,
        model: str,
        api_key: str,
        prompt: str,
        system_prompt: str | None,
        expect_json: bool = False,
    ) -> tuple[str, UsageStats]:
        t0 = time.perf_counter()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        if self.backend == "ollama":
            # Anti-looping untuk model compact 1.5B di Ollama + paksa JSON valid via GBNF grammar
            payload["frequency_penalty"] = 0.55
            payload["presence_penalty"] = 0.25
            if expect_json:
                payload["response_format"] = {"type": "json_object"}
        url = f"{base_url.rstrip('/')}/chat/completions"
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_seconds)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        u = data.get("usage") or {}
        in_tok = int(u.get("prompt_tokens") or estimate_tokens_simple(prompt))
        out_tok = int(u.get("completion_tokens") or estimate_tokens_simple(text))
        latency = (time.perf_counter() - t0) * 1000.0
        return text, UsageStats(
            model_name=self._active_model_label,
            backend=self.backend,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_ms=round(latency, 2),
            estimated_cost_usd=self._compute_cost(in_tok, out_tok),
        )

    def _generate_hf(self, prompt: str, system_prompt: str | None) -> tuple[str, UsageStats]:
        import torch

        self._ensure_hf_loaded()
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if hasattr(self._hf_tokenizer, "apply_chat_template"):
            formatted = self._hf_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = f"{system_prompt or ''}\n\n{prompt}"

        # Pastikan panjang prompt tidak pernah memotong pertanyaan atau tag <|im_start|>assistant di ujung kanan
        max_input_tokens = 12288
        inputs = self._hf_tokenizer(formatted, return_tensors="pt", truncation=False)
        if int(inputs["input_ids"].shape[-1]) > max_input_tokens:
            # Pertahankan 75% awal + 25% akhir (pertanyaan, format JSON, & tag assistant selalu utuh)
            ids = inputs["input_ids"][0]
            head_len = int(max_input_tokens * 0.75)
            tail_len = max_input_tokens - head_len
            kept_ids = torch.cat([ids[:head_len], ids[-tail_len:]], dim=0).unsqueeze(0)
            inputs = {"input_ids": kept_ids, "attention_mask": torch.ones_like(kept_ids)}
        device = next(self._hf_model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        in_tok = int(inputs["input_ids"].shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_tokens,
            "do_sample": self.temperature > 0.0,
            "pad_token_id": self._hf_tokenizer.pad_token_id,
        }
        if self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p

        with torch.inference_mode():
            out_ids = self._hf_model.generate(**inputs, **gen_kwargs)

        new_ids = out_ids[0][in_tok:]
        text = self._hf_tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        out_tok = int(new_ids.shape[-1])
        latency = (time.perf_counter() - t0) * 1000.0
        return text, UsageStats(
            model_name=self._active_model_label,
            backend="huggingface",
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_ms=round(latency, 2),
            estimated_cost_usd=0.0,
        )

    def _generate_mock(self, prompt: str, expect_json: bool) -> tuple[str, UsageStats]:
        """Backend deterministik offline untuk unit test & smoke test end-to-end tanpa server LLM."""
        t0 = time.perf_counter()
        in_tok = estimate_tokens_simple(prompt)

        # Ekstrak bukti pertama jika ada blok === BUKTI DOKUMEN ===
        citations = []
        snippets = []
        for m in re.finditer(
            r"\[BUKTI\s+\d+\]\s+chunk_id=([^\s|]+)\s*\|\s*doc_id=([^\s|]+)\s*\|\s*title=([^|]+)\|\s*pasal=([^|]+)\|\s*status=([^\n]+)\n([^\n]+)",
            prompt,
        ):
            citations.append(
                {
                    "chunk_id": m.group(1).strip(),
                    "doc_id": m.group(2).strip(),
                    "title": m.group(3).strip(),
                    "pasal_or_section": m.group(4).strip(),
                    "validity_status": m.group(5).strip(),
                }
            )
            snippets.append(m.group(6).strip())

        tool_match = re.search(r"=== HASIL TOOL TERVERIFIKASI ===\n(.*?)\n=== PERTANYAAN", prompt, flags=re.DOTALL)
        tool_text = tool_match.group(1).strip() if tool_match else ""

        if expect_json:
            if citations:
                ans_parts = [f"Berdasarkan {citations[0]['title']} ({citations[0]['pasal_or_section']}), {snippets[0][:240]}"]
                if tool_text and tool_text != "Tidak ada tool yang dipanggil.":
                    ans_parts.append(f"Ringkasan hasil tool terverifikasi: {tool_text[:220]}")
                payload = {
                    "answer": " ".join(ans_parts),
                    "citations": citations[:2],
                    "valid_time": f"Status dokumen utama: {citations[0]['validity_status']}",
                    "abstain": False,
                    "abstain_reason": None,
                }
            else:
                payload = {
                    "answer": "Berdasarkan pengetahuan umum PKB Jawa Timur, ketentuan tarif dan prosedur mengacu pada Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 dan UU HKPD Nomor 1 Tahun 2022.",
                    "citations": [],
                    "valid_time": "Mengacu Perda Jatim 8/2023 (tanpa konteks dokumen)",
                    "abstain": False,
                    "abstain_reason": None,
                }
            text = json.dumps(payload, ensure_ascii=False)
        else:
            text = "Tarif dan ketentuan Pajak Kendaraan Bermotor (PKB) di Provinsi Jawa Timur mengacu pada Perda Provinsi Jawa Timur Nomor 8 Tahun 2023 dan UU HKPD Nomor 1 Tahun 2022."

        out_tok = estimate_tokens_simple(text)
        latency = (time.perf_counter() - t0) * 1000.0
        return text, UsageStats(
            model_name=f"mock({self.model_name})",
            backend="mock",
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_ms=round(latency, 2),
            estimated_cost_usd=0.0,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        expect_json: bool = True,
    ) -> tuple[str, UsageStats]:
        """Panggil backend LLM terpilih dan kembalikan (raw_text, UsageStats)."""
        if self.backend == "mock":
            return self._generate_mock(prompt, expect_json=expect_json)
        if self.backend == "ollama":
            return self._generate_ollama_native(
                prompt=prompt,
                system_prompt=system_prompt,
                expect_json=expect_json,
            )
        if self.backend == "openai_compatible":
            api_key = os.getenv(self.api_key_env, "")
            if not self.api_base_url:
                raise ValueError("api_base_url wajib diisi pada configs/base_model.yaml atau env LLM_BASE_URL.")
            return self._generate_openai_style(
                base_url=self.api_base_url,
                model=self.model_name,
                api_key=api_key,
                prompt=prompt,
                system_prompt=system_prompt,
                expect_json=expect_json,
            )
        if self.backend == "huggingface":
            return self._generate_hf(prompt=prompt, system_prompt=system_prompt)

        raise ValueError(f"Backend LLM tidak dikenal: {self.backend}")
