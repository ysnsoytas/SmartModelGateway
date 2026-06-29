import os
import requests
import base64
import time
import io
import email.utils
import re
from importlib import import_module
from PIL import Image
try:
    from google import genai
    from google.genai import types as genai_types
    legacy_genai = None
    NEW_GOOGLE_GENAI_AVAILABLE = True
except ImportError:
    import google.generativeai as legacy_genai
    from google.generativeai.types import HarmCategory, HarmBlockThreshold
    genai = None
    genai_types = None
    NEW_GOOGLE_GENAI_AVAILABLE = False
from dotenv import load_dotenv
import config

load_dotenv(override=True)

class APIClient:
    def __init__(self):
        self.or_key = os.getenv("OPENROUTER_API_KEY")
        self.hf_token = os.getenv("HF_TOKEN")
        self.github_token = os.getenv("GITHUB_TOKEN")
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.together_key = os.getenv("TOGETHER_API_KEY")
        self.mistral_key = os.getenv("MISTRAL_API_KEY")
        self.google_key = os.getenv("GOOGLE_API_KEY", "").strip()
        self.cerebras_key = os.getenv("CEREBRAS_API_KEY", "").strip()
        self.fireworks_key = os.getenv("FIREWORKS_API_KEY", "").strip()
        self.sambanova_key = os.getenv("SAMBANOVA_API_KEY", "").strip()
        self.roboflow_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
        self.replicate_key = (
            os.getenv("REPLICATE_API_TOKEN")
            or os.getenv("REPLICATE_API_KEY")
            or ""
        ).strip()
        self.zai_key = (
            os.getenv("ZAI_API_KEY")
            or os.getenv("Z_AI_API_KEY")
            or os.getenv("ZHIPUAI_API_KEY")
            or ""
        ).strip()
        self._paddle_ocr = None
        self._paddle_ocr_error = None
        self.request_delay = getattr(config, "REQUEST_DELAY_SECONDS", 2)
        self.google_client = (
            genai.Client(api_key=self.google_key)
            if self.google_key and NEW_GOOGLE_GENAI_AVAILABLE
            else None
        )
        if self.google_key and not NEW_GOOGLE_GENAI_AVAILABLE:
            legacy_genai.configure(api_key=self.google_key)

    def _ok(self, content, latency_ms, total_tokens, retry_count, image_scale, input_tokens=0, output_tokens=0):
        return {
            "content": content,
            "latency_ms": round(latency_ms),
            "total_tokens": total_tokens,
            "input_tokens": input_tokens or 0,
            "output_tokens": output_tokens or 0,
            "retry_count": retry_count,
            "image_scale": image_scale,
            "error": None
        }

    def _redact_secrets(self, text):
        text = "" if text is None else str(text)
        for secret in (
            getattr(self, "roboflow_key", ""),
            getattr(self, "zai_key", ""),
            getattr(self, "or_key", ""),
            getattr(self, "hf_token", ""),
            getattr(self, "github_token", ""),
            getattr(self, "google_key", ""),
            getattr(self, "replicate_key", ""),
        ):
            if secret and len(secret) > 6:
                text = text.replace(secret, "[redacted]")
        return text

    def _err(self, message, latency_ms=0, retry_count=0, image_scale=1.0, rate_limited=False, error_type=None):
        message = self._redact_secrets(message)
        error_type = error_type or ("rate_limited" if rate_limited else None)
        return {
            "content": None,
            "latency_ms": round(latency_ms),
            "total_tokens": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "retry_count": retry_count,
            "image_scale": image_scale,
            "error": message,
            "rate_limited": rate_limited,
            "error_type": error_type,
            "invalid_model": error_type == "invalid_model",
            "transient_error": error_type == "transient_network"
        }

    def _is_invalid_model_error(self, error_text):
        error_text = str(error_text).lower()
        markers = (
            "invalid model",
            "invalid_model",
            "not a chat model",
            "model_not_supported",
            "not supported by any provider",
            "unavailable model",
            "no endpoints found",
        )
        return any(marker in error_text for marker in markers)

    def _is_transient_network_error(self, err_text):
        err_text = str(err_text).lower()
        markers = (
            "connection aborted",
            "connection reset",
            "read timed out",
            "write operation timed out",
            "write timed out",
            "timeout",
            "timed out",
        )
        return any(marker in err_text for marker in markers)

    def _http_error_type(self, status_code, error_text):
        error_text = str(error_text).lower()
        if status_code == 401:
            return "auth_error"
        if status_code == 402:
            return "billing_error"
        if status_code == 403:
            return "permission_error"
        if status_code == 429:
            return "rate_limited"
        if self._is_invalid_model_error(error_text):
            return "invalid_model"
        if any(marker in error_text for marker in (
            "insufficient credits",
            "depleted your monthly included credits",
            "insufficient balance",
            "no resource package",
            "purchase credits",
            "pre-paid credits",
        )):
            return "billing_error"
        if any(marker in error_text for marker in (
            "forbidden",
            "permission",
            "not allowed",
            "not enabled",
        )):
            return "permission_error"
        return None

    def _zai_429_error_type(self, error_text):
        error_text = str(error_text).lower()
        if "1113" in error_text or "insufficient balance" in error_text or "no resource package" in error_text:
            return "billing_error"
        if "1311" in error_text or "no api permission" in error_text or "does not yet include access" in error_text:
            return "permission_error"
        return "rate_limited"

    def _is_openrouter_upstream_rate_limit(self, error_text):
        error_text = str(error_text).lower()
        return (
            "temporarily rate-limited upstream" in error_text
            or "add your own key to accumulate your rate limits" in error_text
        )

    def _get_retry_after(self, response):
        """Header'lardan bekleme süresini çekmeye çalışır."""
        # Standard Retry-After
        retry_after = response.headers.get("Retry-After") or response.headers.get("retry-after")
        if retry_after:
            if retry_after.isdigit():
                return int(retry_after)
            try:
                retry_at = email.utils.parsedate_to_datetime(retry_after)
                return max(1, int(retry_at.timestamp() - time.time()))
            except: pass

        # x-ratelimit-reset
        reset_at = response.headers.get("x-ratelimit-reset") or response.headers.get("X-RateLimit-Reset")
        if reset_at:
            try:
                val = float(reset_at)
                if val > 10**10: val /= 1000 # ms to s
                return max(1, int(val - time.time()))
            except: pass
        return None

    def encode_image(self, image_path, scale=1.0):
        if scale >= 1.0:
            with open(image_path, "rb") as f: 
                return base64.b64encode(f.read()).decode('utf-8')
        else:
            with Image.open(image_path) as img:
                new_size = (int(img.width * scale), int(img.height * scale))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
                if img.mode != 'RGB': img = img.convert('RGB')
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=95)
                return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def read_image_bytes(self, image_path, scale=1.0):
        if scale >= 1.0:
            with open(image_path, "rb") as f:
                return f.read()

        with Image.open(image_path) as img:
            new_size = (int(img.width * scale), int(img.height * scale))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=95)
            return buffer.getvalue()

    def image_media_type(self, image_path):
        ext = os.path.splitext(str(image_path).lower())[1]
        if ext == ".png":
            return "image/png"
        if ext in {".jpg", ".jpeg"}:
            return "image/jpeg"
        if ext == ".webp":
            return "image/webp"
        return "image/jpeg"

    def get_openai_config(self, source):
        if source == "OpenRouter":
            return self.or_key, "https://openrouter.ai/api/v1/chat/completions", {}
        elif source == "ZhipuAI":
            return self.zai_key, "https://open.bigmodel.cn/api/paas/v4/chat/completions", {}
        elif source == "GitHub":
            return self.github_token, "https://models.github.ai/inference/chat/completions", {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2026-03-10",
            }
        elif source == "Groq":
            return self.groq_key, "https://api.groq.com/openai/v1/chat/completions", {}
        elif source == "Together":
            return self.together_key, "https://api.together.xyz/v1/chat/completions", {}
        elif source == "Mistral":
            return self.mistral_key, "https://api.mistral.ai/v1/chat/completions", {}
        elif source == "HuggingFace Router":
            return self.hf_token, "https://router.huggingface.co/v1/chat/completions", {}
        elif source == "Cerebras":
            return self.cerebras_key, "https://api.cerebras.ai/v1/chat/completions", {}
        elif source == "Fireworks":
            return self.fireworks_key, "https://api.fireworks.ai/inference/v1/chat/completions", {}
        elif source == "SambaNova":
            return self.sambanova_key, "https://api.sambanova.ai/v1/chat/completions", {}
        return None, None, {}

    def call_openai_compatible(self, model_id, prompt, image_path, api_key, base_url, fallback_prompt=None, extra_headers=None):
        headers = {"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"}
        headers.update(extra_headers or {})
        current_prompt = prompt
        scale = 1.0
        retry_count = 0
        size_retried = False
        refusal_retried = False
        network_retry_count = 0
        t_start = time.time()
        
        wait_time = config.INITIAL_RETRY_DELAY

        while retry_count <= config.MAX_429_RETRIES:
            try:
                img_b64 = self.encode_image(image_path, scale=scale)
                
                prompt_to_send = fallback_prompt if fallback_prompt and refusal_retried else current_prompt
                messages = []
                if isinstance(prompt_to_send, dict):
                    if prompt_to_send.get("system"):
                        messages.append({"role": "system", "content": prompt_to_send["system"]})
                    user_text = prompt_to_send.get("user", "")
                else:
                    user_text = prompt_to_send

                media_type = "image/jpeg" if scale < 1.0 else self.image_media_type(image_path)
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{img_b64}"}}
                ]})
                
                payload = {
                    "model": model_id,
                    "messages": messages,
                    "temperature": config.GENERATION_TEMPERATURE,
                }
                if "openrouter.ai" in str(base_url).lower():
                    payload["reasoning"] = {"exclude": True}
                    payload["include_reasoning"] = False
                
                r = requests.post(base_url, headers=headers, json=payload, timeout=(15, 90))
                latency_ms = (time.time() - t_start) * 1000
                
                if r.status_code == 429:
                    detail = self._redact_secrets(r.text[:500].strip())
                    openrouter_upstream_limited = (
                        "openrouter.ai" in str(base_url).lower()
                        and self._is_openrouter_upstream_rate_limit(detail)
                    )
                    
                    is_or_free = "openrouter.ai" in str(base_url).lower() and str(model_id).endswith(":free")
                    fallback_enabled = getattr(config, "FALLBACK_TO_PAID_ON_OPENROUTER_FREE_RATE_LIMIT", True)
                    
                    if is_or_free and fallback_enabled:
                        paid_model_id = str(model_id).replace(":free", "")
                        print(f"   [!] OpenRouter free route rate-limited. Falling back to paid route: {paid_model_id}")
                        model_id = paid_model_id
                        continue

                    # Rate limit hit, increase the adaptive delay immediately
                    self.request_delay = min(30.0, self.request_delay + 5.0)
                    print(f"   [!] Rate limit algılandı. Gecikme süresi {self.request_delay:.1f} saniyeye çıkarıldı.")

                    if (
                        openrouter_upstream_limited
                        and getattr(config, "OPENROUTER_UPSTREAM_RATE_LIMIT_FAST_FAIL", True)
                    ):
                        if detail:
                            print(f"   [!] OpenRouter upstream limit: {detail[:180]}")
                        return self._err(
                            f"Hata: 429 - {detail[:300]}",
                            latency_ms=latency_ms,
                            retry_count=retry_count,
                            image_scale=scale,
                            rate_limited=True,
                            error_type="upstream_rate_limited",
                        )
                    if openrouter_upstream_limited:
                        if retry_count >= config.MAX_429_RETRIES:
                            return self._err(
                                f"Hata: 429 - {detail[:300]}",
                                latency_ms=latency_ms,
                                retry_count=retry_count,
                                image_scale=scale,
                                rate_limited=True,
                                error_type="upstream_rate_limited",
                            )
                    elif retry_count >= config.MAX_429_RETRIES:
                        if detail:
                            return self._err(
                                f"Hata: 429 - {detail[:300]}",
                                latency_ms=latency_ms,
                                retry_count=retry_count,
                                image_scale=scale,
                                rate_limited=True,
                            )
                        return self._err(
                            "Hata: Maksimum deneme sayısına ulaşıldı (429)",
                            latency_ms=latency_ms,
                            retry_count=retry_count,
                            image_scale=scale,
                            rate_limited=True,
                        )
                    retry_after = self._get_retry_after(r)
                    actual_wait = min(retry_after or wait_time, config.MAX_WAIT_SECONDS)
                    retry_count += 1
                    if detail:
                        print(f"   [!] 429 Limit (API): {detail[:180]}")
                    print(f"   [!] {actual_wait}s bekleniyor... (Retry {retry_count}/{config.MAX_429_RETRIES})", flush=True)
                    time.sleep(actual_wait)
                    wait_time = min(wait_time * config.RETRY_BACKOFF_FACTOR, config.MAX_WAIT_SECONDS)
                    continue
                
                if r.status_code == 400 and self._is_invalid_model_error(r.text):
                    return self._err(
                        f"Hata: {r.status_code} - {r.text[:300]}",
                        latency_ms=latency_ms,
                        retry_count=retry_count,
                        image_scale=scale,
                        error_type="invalid_model",
                    )

                if r.status_code in [400, 413] and not size_retried:
                    error_text = r.text[:500]
                    size_error = r.status_code == 413 or any(
                        marker in error_text.lower()
                        for marker in ("size", "too large", "payload", "image", "token", "context")
                    )
                    if size_error:
                        print(f"   [!] Boyut Hatası ({r.status_code}), görsel %50 küçültülüyor...")
                        scale = 0.5
                        size_retried = True
                        continue

                if r.status_code == 200:
                    # Decay request delay back to config default slowly on success
                    config_delay = getattr(config, "REQUEST_DELAY_SECONDS", 2)
                    if self.request_delay > config_delay:
                        self.request_delay = max(config_delay, self.request_delay - 0.5)

                    resp_json = r.json()
                    message = resp_json["choices"][0].get("message", {})
                    content = message.get("content") or ""
                    usage = resp_json.get("usage", {})
                    input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                    output_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
                    total_tokens = usage.get("total_tokens", input_tokens + output_tokens)

                    if not str(content).strip():
                        return self._err(
                            "Hata: API bos content dondurdu",
                            latency_ms=latency_ms,
                            retry_count=retry_count,
                            image_scale=scale,
                            error_type="empty_content",
                        )
                    
                    refusal_keywords = ["i cannot", "sorry", "as an ai", "i'm unable", "unable to process"]
                    if any(kw in content.lower() for kw in refusal_keywords) and not refusal_retried:
                        print(f"   [!] Reddetme yakalandı, Agresif Prompt deneniyor...")
                        current_prompt = fallback_prompt
                        refusal_retried = True
                        retry_count += 1
                        continue
                        
                    return self._ok(
                        content,
                        latency_ms,
                        total_tokens,
                        retry_count,
                        scale,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )
                
                error_type = self._http_error_type(r.status_code, r.text)
                return self._err(
                    f"Hata: {r.status_code} - {self._redact_secrets(r.text[:300])}",
                    latency_ms=latency_ms,
                    retry_count=retry_count,
                    rate_limited=r.status_code == 429,
                    error_type=error_type,
                )
            
            except Exception as e:
                err_text = str(e)
                if "429" in err_text:
                    if retry_count >= config.MAX_429_RETRIES:
                        return self._err(
                            "Hata: Maksimum deneme sayısına ulaşıldı (429)",
                            latency_ms=(time.time()-t_start)*1000,
                            retry_count=retry_count,
                            image_scale=scale,
                            rate_limited=True,
                        )
                    actual_wait = min(wait_time, config.MAX_WAIT_SECONDS)
                    print(f"   [!] 429 Hatası (Exception). {actual_wait}s bekleniyor...", flush=True)
                    time.sleep(actual_wait)
                    wait_time = min(wait_time * config.RETRY_BACKOFF_FACTOR, config.MAX_WAIT_SECONDS)
                    retry_count += 1
                    continue
                if (
                    self._is_transient_network_error(err_text)
                    and network_retry_count < config.MAX_TRANSIENT_NETWORK_RETRIES
                ):
                    network_retry_count += 1
                    retry_count += 1
                    if not size_retried:
                        scale = 0.5
                        size_retried = True
                        print("   [!] Network timeout, görsel %50 küçültülüp tekrar deneniyor...")
                    else:
                        print("   [!] Network timeout, istek tekrar deneniyor...")
                    continue

                error_type = "transient_network" if self._is_transient_network_error(err_text) else None
                return self._err(
                    f"Hata: {err_text}",
                    latency_ms=(time.time()-t_start)*1000,
                    retry_count=retry_count,
                    image_scale=scale,
                    error_type=error_type,
                )
        
        return self._err("Hata: Maksimum deneme sayısına ulaşıldı (429)", rate_limited=True)

    def call_google_direct(self, model_id, prompt, image_path, fallback_prompt=None):
        if not self.google_key:
            return self._err("Hata: GOOGLE_API_KEY eksik")

        if NEW_GOOGLE_GENAI_AVAILABLE:
            safety_settings = [
                genai_types.SafetySetting(
                    category=genai_types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                    threshold=genai_types.HarmBlockThreshold.BLOCK_NONE,
                ),
                genai_types.SafetySetting(
                    category=genai_types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    threshold=genai_types.HarmBlockThreshold.BLOCK_NONE,
                ),
                genai_types.SafetySetting(
                    category=genai_types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                    threshold=genai_types.HarmBlockThreshold.BLOCK_NONE,
                ),
                genai_types.SafetySetting(
                    category=genai_types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                    threshold=genai_types.HarmBlockThreshold.BLOCK_NONE,
                ),
            ]
        else:
            safety_settings = {
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            }
        current_prompt = prompt
        scale = 1.0
        retry_count = 0
        size_retried = False
        refusal_retried = False
        t_start = time.time()
        wait_time = config.INITIAL_RETRY_DELAY

        while retry_count <= config.MAX_429_RETRIES:
            try:
                model_name = model_id
                raw_bytes = self.read_image_bytes(image_path, scale=scale)
                media_type = "image/jpeg" if scale < 1.0 else self.image_media_type(image_path)

                if isinstance(current_prompt, dict):
                    sys_instr = current_prompt.get("system")
                    user_text = current_prompt.get("user", "")
                else:
                    sys_instr = None
                    user_text = current_prompt

                if NEW_GOOGLE_GENAI_AVAILABLE:
                    generate_config = genai_types.GenerateContentConfig(
                        temperature=config.GENERATION_TEMPERATURE,
                        systemInstruction=sys_instr,
                        safetySettings=safety_settings,
                    )
                    response = self.google_client.models.generate_content(
                        model=model_name,
                        contents=[
                            user_text,
                            genai_types.Part.from_bytes(data=raw_bytes, mime_type=media_type),
                        ],
                        config=generate_config,
                    )
                else:
                    if sys_instr:
                        model = legacy_genai.GenerativeModel(
                            model_name=model_name,
                            safety_settings=safety_settings,
                            system_instruction=sys_instr,
                        )
                    else:
                        model = legacy_genai.GenerativeModel(
                            model_name=model_name,
                            safety_settings=safety_settings,
                        )
                    response = model.generate_content(
                        [user_text, {"mime_type": media_type, "data": raw_bytes}],
                        generation_config={"temperature": config.GENERATION_TEMPERATURE},
                    )
                latency_ms = (time.time() - t_start) * 1000
                
                if response and hasattr(response, 'text'):
                    # Decay request delay back to config default slowly on success
                    config_delay = getattr(config, "REQUEST_DELAY_SECONDS", 2)
                    if self.request_delay > config_delay:
                        self.request_delay = max(config_delay, self.request_delay - 0.5)

                    content = response.text
                    usage = getattr(response, "usage_metadata", None)
                    input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
                    output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
                    total_tokens = getattr(usage, "total_token_count", input_tokens + output_tokens) if usage else 0
                    
                    refusal_keywords = ["i cannot", "sorry", "as an ai", "i'm unable"]
                    if any(kw in content.lower() for kw in refusal_keywords) and not refusal_retried:
                        current_prompt = fallback_prompt
                        refusal_retried = True
                        retry_count += 1
                        continue
                    return self._ok(
                        content,
                        latency_ms,
                        total_tokens,
                        retry_count,
                        scale,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )
                
                return self._err("Hata: Google yanıt üretmedi", latency_ms=latency_ms)

            except Exception as e:
                err_str = str(e).lower()
                if "429" in err_str or "quota" in err_str or "resource_exhausted" in err_str:
                    # Rate limit/quota hit, increase the adaptive delay immediately
                    self.request_delay = min(30.0, self.request_delay + 5.0)
                    print(f"   [!] Google rate/kota limiti algılandı. Gecikme süresi {self.request_delay:.1f} saniyeye çıkarıldı.")

                    if retry_count >= config.MAX_429_RETRIES:
                        return self._err(
                            "Hata: Google Maksimum deneme (429)",
                            latency_ms=(time.time()-t_start)*1000,
                            retry_count=retry_count,
                            image_scale=scale,
                            rate_limited=True,
                        )
                    actual_wait = min(wait_time, config.MAX_WAIT_SECONDS)
                    retry_count += 1
                    print(f"   [!] Google 429/Kota. {actual_wait}s bekleniyor... (Retry {retry_count}/{config.MAX_429_RETRIES})", flush=True)
                    time.sleep(actual_wait)
                    wait_time = min(wait_time * config.RETRY_BACKOFF_FACTOR, config.MAX_WAIT_SECONDS)
                    continue
                if "size" in err_str and not size_retried:
                    scale = 0.5
                    size_retried = True
                    continue
                return self._err(f"Hata Google: {str(e)}", latency_ms=(time.time()-t_start)*1000)
        
        return self._err("Hata: Google Maksimum deneme (429)", rate_limited=True)

    def call_huggingface(self, model_id, prompt, image_path):
        if not self.hf_token: return self._err("Hata: HF_TOKEN eksik")
        api_url = f"https://api-inference.huggingface.co/models/{model_id}"
        headers = {"Authorization": f"Bearer {self.hf_token.strip()}"}
        t_start = time.time()
        try:
            with open(image_path, "rb") as f: img_data = f.read()
            r = requests.post(api_url, headers=headers, data=img_data, timeout=60)
            latency_ms = (time.time() - t_start) * 1000
            if r.status_code == 200:
                return self._ok(str(r.json()), latency_ms, 0, 0, 1.0)
            return self._err(f"Hata HF: {r.status_code}", latency_ms=latency_ms, rate_limited=(r.status_code == 429))
        except Exception as e:
            return self._err(f"Hata HF: {str(e)}", latency_ms=(time.time()-t_start)*1000)

    def _extract_zai_layout_text(self, response_json):
        md_results = response_json.get("md_results") if isinstance(response_json, dict) else None
        if isinstance(md_results, str) and md_results.strip():
            return md_results.strip()

        lines = []
        layout_details = response_json.get("layout_details") if isinstance(response_json, dict) else []
        for page in layout_details or []:
            if not isinstance(page, list):
                continue
            for item in page:
                if not isinstance(item, dict) or item.get("label") == "image":
                    continue
                content = item.get("content")
                if isinstance(content, str) and content.strip():
                    lines.append(content.strip())
        return "\n".join(lines).strip()

    def call_zai_glm_ocr(self, model_id, prompt, image_path, fallback_prompt=None):
        if not self.zai_key:
            return self._err("Hata: Z.ai API Anahtari eksik")

        headers = {
            "Authorization": f"Bearer {self.zai_key}",
            "Content-Type": "application/json",
        }
        base_url = "https://api.z.ai/api/paas/v4/layout_parsing"
        scale = 1.0
        retry_count = 0
        size_retried = False
        raw_base64_retried = False
        network_retry_count = 0
        t_start = time.time()
        wait_time = config.INITIAL_RETRY_DELAY
        last_error_message = "Hata: Z.ai maksimum deneme sayisina ulasildi"

        while retry_count <= config.MAX_429_RETRIES:
            try:
                img_b64 = self.encode_image(image_path, scale=scale)
                if raw_base64_retried:
                    file_payload = img_b64
                else:
                    media_type = self.image_media_type(image_path)
                    file_payload = f"data:{media_type};base64,{img_b64}"

                payload = {
                    "model": model_id or "glm-ocr",
                    "file": file_payload,
                    "return_crop_images": False,
                    "need_layout_visualization": False,
                }

                r = requests.post(base_url, headers=headers, json=payload, timeout=(15, 120))
                latency_ms = (time.time() - t_start) * 1000

                if r.status_code == 429:
                    detail = r.text[:500].strip()
                    error_type = self._zai_429_error_type(detail)
                    is_rate_limited = error_type == "rate_limited"
                    if not is_rate_limited:
                        message = "Hata: Z.ai 429"
                        if detail:
                            message = f"{message} - {detail[:300]}"
                        return self._err(
                            message,
                            latency_ms=latency_ms,
                            retry_count=retry_count,
                            image_scale=scale,
                            rate_limited=False,
                            error_type=error_type,
                        )
                    if retry_count >= config.MAX_429_RETRIES:
                        message = "Hata: Z.ai 429"
                        if detail:
                            message = f"{message} - {detail[:300]}"
                        return self._err(
                            message,
                            latency_ms=latency_ms,
                            retry_count=retry_count,
                            image_scale=scale,
                            rate_limited=True,
                            error_type=error_type,
                        )
                    retry_after = self._get_retry_after(r)
                    actual_wait = min(retry_after or wait_time, config.MAX_WAIT_SECONDS)
                    retry_count += 1
                    if detail:
                        print(f"   [!] Z.ai 429: {detail[:180]}")
                    print(f"   [!] {actual_wait}s bekleniyor... (Retry {retry_count}/{config.MAX_429_RETRIES})")
                    last_error_message = "Hata: Z.ai 429"
                    if detail:
                        last_error_message = f"{last_error_message} - {detail[:300]}"
                    time.sleep(actual_wait)
                    wait_time = min(wait_time * config.RETRY_BACKOFF_FACTOR, config.MAX_WAIT_SECONDS)
                    continue

                if r.status_code in [400, 413]:
                    error_text = r.text[:500]
                    lower_error = error_text.lower()
                    size_error = r.status_code == 413 or any(
                        marker in lower_error
                        for marker in ("size", "too large", "payload", "image", "file")
                    )
                    if size_error and not size_retried:
                        print(f"   [!] Z.ai boyut/form hatasi ({r.status_code}), gorsel %50 kucultuluyor...")
                        scale = 0.5
                        size_retried = True
                        continue
                    if "base64" in lower_error and not raw_base64_retried:
                        raw_base64_retried = True
                        continue

                if r.status_code == 200:
                    resp_json = r.json()
                    content = self._extract_zai_layout_text(resp_json)
                    usage = resp_json.get("usage", {}) if isinstance(resp_json, dict) else {}
                    input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
                    output_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
                    total_tokens = usage.get("total_tokens", input_tokens + output_tokens)
                    return self._ok(
                        content,
                        latency_ms,
                        total_tokens,
                        retry_count,
                        scale,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                    )

                return self._err(
                    f"Hata: Z.ai {r.status_code} - {r.text[:300]}",
                    latency_ms=latency_ms,
                    retry_count=retry_count,
                    image_scale=scale,
                )

            except Exception as e:
                err_text = str(e)
                if (
                    self._is_transient_network_error(err_text)
                    and network_retry_count < config.MAX_TRANSIENT_NETWORK_RETRIES
                ):
                    last_error_message = f"Hata Z.ai: {err_text}"
                    network_retry_count += 1
                    retry_count += 1
                    if not size_retried:
                        scale = 0.5
                        size_retried = True
                        print("   [!] Z.ai network timeout, gorsel %50 kucultulup tekrar deneniyor...")
                    else:
                        print("   [!] Z.ai network timeout, istek tekrar deneniyor...")
                    continue

                error_type = "transient_network" if self._is_transient_network_error(err_text) else None
                return self._err(
                    f"Hata Z.ai: {err_text}",
                    latency_ms=(time.time() - t_start) * 1000,
                    retry_count=retry_count,
                    image_scale=scale,
                    error_type=error_type,
                )

        return self._err(last_error_message, retry_count=retry_count, image_scale=scale, rate_limited="429" in last_error_message)

    def _get_paddle_ocr(self):
        if self._paddle_ocr is not None:
            return self._paddle_ocr, None
        if self._paddle_ocr_error:
            return None, self._paddle_ocr_error

        try:
            PaddleOCR = import_module("paddleocr").PaddleOCR
        except Exception as exc:
            self._paddle_ocr_error = (
                "paddleocr paketi kurulu degil. "
                "Kurulum icin: pip install paddleocr paddlepaddle"
            )
            return None, f"{self._paddle_ocr_error} ({exc})"

        lang = os.getenv("PADDLEOCR_LANG", "en")
        attempts = [
            {"use_angle_cls": True, "lang": lang, "show_log": False},
            {"use_textline_orientation": True, "lang": lang},
            {"lang": lang},
        ]
        last_error = None
        for kwargs in attempts:
            try:
                self._paddle_ocr = PaddleOCR(**kwargs)
                return self._paddle_ocr, None
            except Exception as exc:
                last_error = exc

        self._paddle_ocr_error = f"PaddleOCR baslatilamadi: {last_error}"
        return None, self._paddle_ocr_error

    def _extract_paddle_text(self, result):
        lines = []

        def append_text(value):
            if isinstance(value, str):
                value = value.strip()
                if value:
                    lines.append(value)

        def visit(obj):
            if obj is None:
                return

            if isinstance(obj, dict):
                for key in ("rec_texts", "texts"):
                    values = obj.get(key)
                    if isinstance(values, list):
                        for value in values:
                            append_text(value)
                        return
                for key in ("text", "content"):
                    append_text(obj.get(key))
                for key in ("res", "result", "ocr_result", "data"):
                    if key in obj:
                        visit(obj[key])
                return

            if isinstance(obj, tuple):
                if len(obj) >= 1 and isinstance(obj[0], str):
                    append_text(obj[0])
                    return
                for item in obj:
                    visit(item)
                return

            if isinstance(obj, list):
                if len(obj) == 2 and isinstance(obj[1], (tuple, list)):
                    value = obj[1][0] if obj[1] else None
                    if isinstance(value, str):
                        append_text(value)
                        return
                if obj and all(isinstance(item, str) for item in obj):
                    for item in obj:
                        append_text(item)
                    return
                for item in obj:
                    visit(item)

        visit(result)
        return "\n".join(lines).strip()

    def call_paddleocr(self, model_id, prompt, image_path, fallback_prompt=None):
        t_start = time.time()
        ocr, error = self._get_paddle_ocr()
        if error:
            return self._err(
                f"Hata PaddleOCR: {error}",
                latency_ms=(time.time() - t_start) * 1000,
                error_type="dependency_missing",
            )

        try:
            if hasattr(ocr, "ocr"):
                try:
                    result = ocr.ocr(image_path, cls=True)
                except TypeError:
                    result = ocr.ocr(image_path)
            elif hasattr(ocr, "predict"):
                result = ocr.predict(input=image_path)
            else:
                return self._err(
                    "Hata PaddleOCR: desteklenen ocr/predict metodu bulunamadi",
                    latency_ms=(time.time() - t_start) * 1000,
                )

            content = self._extract_paddle_text(result)
            return self._ok(content, (time.time() - t_start) * 1000, 0, 0, 1.0)
        except Exception as exc:
            return self._err(
                f"Hata PaddleOCR: {exc}",
                latency_ms=(time.time() - t_start) * 1000,
            )

    def _extract_roboflow_text(self, response_json):
        candidates = []

        def visit(obj, key=None):
            if obj is None:
                return
            if isinstance(obj, str):
                if key in {
                    "response",
                    "parsed_output",
                    "output",
                    "text",
                    "content",
                    "result",
                    "prediction",
                }:
                    candidates.append(obj.strip())
                return
            if isinstance(obj, dict):
                for child_key, value in obj.items():
                    visit(value, child_key)
                return
            if isinstance(obj, list):
                for item in obj:
                    visit(item, key)

        visit(response_json)
        return "\n".join(candidate for candidate in candidates if candidate).strip()

    def _roboflow_prompt_text(self, prompt):
        if isinstance(prompt, dict):
            parts = [
                prompt.get("system", "").strip(),
                prompt.get("user", "").strip(),
            ]
            prompt = "\n\n".join(part for part in parts if part)
        prompt = str(prompt or "").strip()
        return prompt or "Text Recognition:"

    def call_roboflow_glm_ocr(self, model_id, prompt, image_path, fallback_prompt=None):
        if not self.roboflow_key:
            return self._err("Hata: ROBOFLOW_API_KEY eksik")

        base_urls = [
            os.getenv("ROBOFLOW_API_URL", "").strip(),
            "http://127.0.0.1:9001",
            "https://infer.roboflow.com",
            "https://serverless.roboflow.com",
            "https://detect.roboflow.com",
        ]
        base_urls = [url.rstrip("/") for url in base_urls if url.strip()]
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.roboflow_key}",
        }
        t_start = time.time()

        img_b64 = self.encode_image(image_path)
        prompt_text = self._roboflow_prompt_text(prompt)
        payload = {
            "api_key": self.roboflow_key,
            "model_id": model_id or "glm-ocr",
            "prompt": prompt_text,
            "image": {
                "type": "base64",
                "value": img_b64,
            },
        }

        last_error = None
        for base_url in base_urls:
            for endpoint in ("/infer/lmm", f"/infer/lmm/{model_id or 'glm-ocr'}"):
                try:
                    url = f"{base_url}{endpoint}?api_key={self.roboflow_key}"
                    r = requests.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=(15, 180),
                    )
                    latency_ms = (time.time() - t_start) * 1000
                    if r.status_code == 200:
                        response_json = r.json()
                        content = self._extract_roboflow_text(response_json)
                        if not content:
                            content = str(response_json)
                        return self._ok(content, latency_ms, 0, 0, 1.0)

                    detail = r.text[:500].strip()
                    last_error = f"Hata: Roboflow {r.status_code} - {detail}"
                    if r.status_code in {401, 402, 403}:
                        error_type = "billing_error" if r.status_code == 402 else "permission_error"
                        return self._err(
                            last_error,
                            latency_ms=latency_ms,
                            error_type=error_type,
                        )
                    if r.status_code == 429:
                        return self._err(
                            last_error,
                            latency_ms=latency_ms,
                            rate_limited=True,
                        )
                    if r.status_code not in {404, 405}:
                        return self._err(last_error, latency_ms=latency_ms)
                except Exception as exc:
                    last_error = f"Hata Roboflow: {exc}"
                    if isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.ConnectTimeout)):
                        continue
                    if not self._is_transient_network_error(str(exc)):
                        return self._err(last_error, latency_ms=(time.time() - t_start) * 1000)

        return self._err(last_error or "Hata Roboflow: endpoint bulunamadi", latency_ms=(time.time() - t_start) * 1000)

    def _replicate_prompt_text(self, prompt):
        if isinstance(prompt, dict):
            parts = [
                prompt.get("system", "").strip(),
                prompt.get("user", "").strip(),
            ]
            prompt = "\n\n".join(part for part in parts if part)
        return str(prompt or "").strip()

    def _extract_replicate_text(self, output):
        if output is None:
            return ""
        if isinstance(output, str):
            return output.strip()
        if isinstance(output, list):
            return "".join(self._extract_replicate_text(item) for item in output).strip()
        if isinstance(output, dict):
            for key in ("text", "output", "result", "content", "response"):
                if key in output:
                    text = self._extract_replicate_text(output[key])
                    if text:
                        return text
            return str(output)
        return str(output).strip()

    def call_replicate_glm_ocr(self, model_id, prompt, image_path, fallback_prompt=None):
        if not self.replicate_key:
            return self._err("Hata: REPLICATE_API_TOKEN eksik")

        headers = {
            "Authorization": f"Bearer {self.replicate_key}",
            "Content-Type": "application/json",
            "Prefer": "wait=60",
        }
        model_id = model_id or "lucataco/glm-ocr"
        task = os.getenv("REPLICATE_GLM_OCR_TASK", "text").strip() or "text"
        max_new_tokens = int(os.getenv("REPLICATE_GLM_OCR_MAX_NEW_TOKENS", "4096"))
        image_data = f"data:{self.image_media_type(image_path)};base64,{self.encode_image(image_path)}"
        input_payload = {
            "task": task,
            "image": image_data,
            "max_new_tokens": max_new_tokens,
        }
        if task == "custom":
            input_payload["custom_prompt"] = self._replicate_prompt_text(prompt)

        t_start = time.time()
        try:
            payload = {"input": input_payload}
            endpoint = f"https://api.replicate.com/v1/models/{model_id}/predictions"
            r = requests.post(endpoint, headers=headers, json=payload, timeout=(15, 90))
            latency_ms = (time.time() - t_start) * 1000
            if r.status_code == 404:
                model_resp = requests.get(
                    f"https://api.replicate.com/v1/models/{model_id}",
                    headers=headers,
                    timeout=(15, 60),
                )
                if model_resp.status_code == 200:
                    latest_version = (model_resp.json().get("latest_version") or {}).get("id")
                    if latest_version:
                        payload = {"version": latest_version, "input": input_payload}
                        r = requests.post(
                            "https://api.replicate.com/v1/predictions",
                            headers=headers,
                            json=payload,
                            timeout=(15, 90),
                        )
                        latency_ms = (time.time() - t_start) * 1000

            if r.status_code not in {200, 201}:
                error_type = None
                if r.status_code in {401, 403}:
                    error_type = "permission_error"
                elif r.status_code == 402:
                    error_type = "billing_error"
                return self._err(
                    f"Hata: Replicate {r.status_code} - {r.text[:400]}",
                    latency_ms=latency_ms,
                    error_type=error_type,
                    rate_limited=r.status_code == 429,
                )

            prediction = r.json()
            status = prediction.get("status")
            get_url = (prediction.get("urls") or {}).get("get")
            poll_count = 0
            while status in {"starting", "processing", "queued"} and get_url and poll_count < 120:
                time.sleep(2)
                poll_count += 1
                poll = requests.get(get_url, headers=headers, timeout=(15, 60))
                latency_ms = (time.time() - t_start) * 1000
                if poll.status_code != 200:
                    return self._err(
                        f"Hata: Replicate poll {poll.status_code} - {poll.text[:400]}",
                        latency_ms=latency_ms,
                    )
                prediction = poll.json()
                status = prediction.get("status")

            latency_ms = (time.time() - t_start) * 1000
            if status != "succeeded":
                error_detail = prediction.get("error") or prediction
                return self._err(
                    f"Hata: Replicate prediction {status} - {str(error_detail)[:400]}",
                    latency_ms=latency_ms,
                    retry_count=poll_count,
                )

            content = self._extract_replicate_text(prediction.get("output"))
            metrics = prediction.get("metrics") or {}
            total_tokens = metrics.get("total_tokens") or 0
            return self._ok(
                content,
                latency_ms,
                total_tokens,
                poll_count,
                1.0,
            )
        except Exception as exc:
            return self._err(
                f"Hata Replicate: {exc}",
                latency_ms=(time.time() - t_start) * 1000,
                error_type="transient_network" if self._is_transient_network_error(str(exc)) else None,
            )

    def send_request(self, model_id, source, prompt, image_path=None, fallback_prompt=None):
        # Her istek öncesi adaptif mola
        if self.request_delay > 0:
            time.sleep(self.request_delay)

        fb_prompt = fallback_prompt or "Extract all visible text from the image. Return plain text only."
        
        if source == "Google Direct":
            return self.call_google_direct(model_id, prompt, image_path, fb_prompt)
        elif source == "HuggingFace":
            return self.call_huggingface(model_id, prompt, image_path)
        elif source == "Z.ai GLM-OCR":
            return self.call_zai_glm_ocr(model_id, prompt, image_path, fb_prompt)
        elif source == "PaddleOCR":
            return self.call_paddleocr(model_id, prompt, image_path, fb_prompt)
        elif source == "Roboflow GLM-OCR":
            return self.call_roboflow_glm_ocr(model_id, prompt, image_path, fb_prompt)
        elif source == "Replicate GLM-OCR":
            return self.call_replicate_glm_ocr(model_id, prompt, image_path, fb_prompt)
        else:
            api_key, base_url, extra_headers = self.get_openai_config(source)
            if not api_key: return self._err(f"Hata: {source} API Anahtarı eksik")
            return self.call_openai_compatible(model_id, prompt, image_path, api_key, base_url, fb_prompt, extra_headers)
