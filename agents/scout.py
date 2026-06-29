import os

try:
    from google import genai
    legacy_genai = None
    NEW_GOOGLE_GENAI_AVAILABLE = True
except ImportError:
    import google.generativeai as legacy_genai
    genai = None
    NEW_GOOGLE_GENAI_AVAILABLE = False
import requests
from dotenv import load_dotenv

import config


load_dotenv(override=True)


class Scout:
    VISION_KEYWORDS = (
        "vision",
        "visual",
        "vl",
        "vlm",
        "multimodal",
        "image",
        "ocr",
        "pixtral",
        "llava",
        "internvl",
        "idefics",
        "paligemma",
        "qwen2.5-vl",
        "qwen2-vl",
        "qwen-vl",
        "llama-4",
        "maverick",
        "scout",
        "gemma-3",
        "phi-3-vision",
        "phi-4-multimodal",
        "molmo",
        "minicpm",
        "ovis",
    )

    EXCLUDED_KEYWORDS = (
        "audio",
        "asr",
        "embedding",
        "flash-image",
        "guard",
        "image-preview",
        "imagen",
        "moderation",
        "nano-banana",
        "rerank",
        "speech",
        "stable-diffusion",
        "text-to-image",
        "tts",
        "whisper",
    )

    SOURCE_EXCLUDED_KEYWORDS = {
        "Mistral": (
            "mistral-ocr",
        ),
        "HuggingFace Router": (
            "chandra-ocr",
            "docvqa",
            "doc-vqa",
            "drivellm",
            "fin_vqa",
            "gme-",
            "internvl_test",
            "internvltest",
            "tinyllava",
            "zero-to-cad",
        ),
    }

    HF_ROUTER_CHAT_KEYWORDS = (
        "assistant",
        "chat",
        "gemma-3",
        "gemma-4",
        "instruct",
        "llama-4",
        "pixtral",
        "qwen2.5-vl",
        "qwen3-vl",
        "thinking",
    )

    LOCAL_WEIGHT_KEYWORDS = (
        "deepseek",
        "gemma",
        "idefics",
        "internvl",
        "llama",
        "llava",
        "minicpm",
        "mistral",
        "mixtral",
        "molmo",
        "ovis",
        "paligemma",
        "phi",
        "pixtral",
        "qwen",
    )

    OCR_STRONG_KEYWORDS = (
        "ocr",
        "receipt",
        "invoice",
        "document",
        "qwen-vl",
        "qwen2-vl",
        "qwen2.5-vl",
        "internvl",
        "pixtral",
        "llama-4",
        "gemma-3",
        "llava",
        "minicpm",
    )

    PROVIDER_BONUS = {
        "OpenRouter": 8,
        "GitHub": 8,
        "Groq": 8,
        "Mistral": 8,
        "HuggingFace Router": 6,
        "Google Direct": 5,
        "Fireworks": 6,
        "SambaNova": 6,
        "Cerebras": 4,
    }

    def __init__(self):
        self.or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.hf_token = os.getenv("HF_TOKEN", "").strip()
        self.github_token = os.getenv("GITHUB_TOKEN", "").strip()
        self.groq_key = os.getenv("GROQ_API_KEY", "").strip()
        self.together_key = os.getenv("TOGETHER_API_KEY", "").strip()
        self.mistral_key = os.getenv("MISTRAL_API_KEY", "").strip()
        self.google_key = os.getenv("GOOGLE_API_KEY", "").strip()
        self.cerebras_key = os.getenv("CEREBRAS_API_KEY", "").strip()
        self.fireworks_key = os.getenv("FIREWORKS_API_KEY", "").strip()
        self.fireworks_account_id = os.getenv("FIREWORKS_ACCOUNT_ID", "fireworks").strip()
        self.sambanova_key = os.getenv("SAMBANOVA_API_KEY", "").strip()

        self.require_vision = getattr(config, "SCOUT_REQUIRE_VISION", True)
        self.require_open_weight = getattr(config, "SCOUT_REQUIRE_OPEN_WEIGHT", False)
        self.require_free_models = getattr(config, "SCOUT_REQUIRE_FREE_MODELS", False)
        self.max_models_per_provider = getattr(config, "SCOUT_MAX_MODELS_PER_PROVIDER", 0)
        self.source_model_limits = getattr(config, "SCOUT_SOURCE_MODEL_LIMITS", {})

    def _get_json(self, url, headers=None, timeout=15):
        response = requests.get(url, headers=headers or {}, timeout=timeout)
        response.raise_for_status()
        return response.json()

    def _text_blob(self, *values):
        parts = []
        def append_value(value):
            if value is None:
                return
            if isinstance(value, (list, tuple, set)):
                for item in value:
                    append_value(item)
            elif isinstance(value, dict):
                for key, val in value.items():
                    if isinstance(val, bool):
                        if val:
                            parts.append(str(key))
                    elif isinstance(val, (dict, list, tuple, set)):
                        append_value(val)
                    else:
                        parts.append(f"{key} {val}")
            else:
                parts.append(str(value))

        for value in values:
            append_value(value)
        return " ".join(parts).lower()

    def _has_keyword(self, text, keywords):
        return any(keyword in text for keyword in keywords)

    def _supports_vision(self, model, text=None):
        text = text or self._text_blob(model)
        input_modalities = (
            model.get("supported_input_modalities")
            or model.get("input_modalities")
            or model.get("inputModalities")
            or model.get("architecture", {}).get("input_modalities")
            or []
        )
        output_modalities = (
            model.get("supported_output_modalities")
            or model.get("output_modalities")
            or model.get("outputModalities")
            or []
        )
        capabilities = model.get("capabilities") or {}
        if isinstance(capabilities, dict):
            capability_vision = bool(capabilities.get("vision") or capabilities.get("image"))
            has_explicit_capability = "vision" in capabilities or "image" in capabilities
        else:
            capability_values = [str(item).lower() for item in capabilities]
            capability_vision = any(item in {"vision", "image", "multimodal"} for item in capability_values)
            has_explicit_capability = False

        has_image_input = "image" in [str(item).lower() for item in input_modalities]
        has_text_output = not output_modalities or "text" in [str(item).lower() for item in output_modalities]

        if has_explicit_capability:
            return capability_vision
        if input_modalities:
            return has_image_input and has_text_output

        return self._has_keyword(text, self.VISION_KEYWORDS)

    def _is_excluded(self, model, text=None):
        text = text or self._text_blob(model)
        return self._has_keyword(text, self.EXCLUDED_KEYWORDS)

    def _is_source_excluded(self, source, text):
        return self._has_keyword(text, self.SOURCE_EXCLUDED_KEYWORDS.get(source, ()))

    def _supports_chat_endpoint(self, source, model_id, model, text):
        if source == "Mistral":
            capabilities = model.get("capabilities") or {}
            if isinstance(capabilities, dict) and capabilities.get("completion_chat") is False:
                return False

        if source == "HuggingFace Router":
            return self._has_keyword(text, self.HF_ROUTER_CHAT_KEYWORDS)

        return True

    def _is_free_route(self, model_id, model):
        pricing = model.get("pricing") or {}
        pricing_values = [str(value) for value in pricing.values() if value is not None]
        free_pricing = bool(pricing_values) and all(value in {"0", "0.0", "0.000000", "0.00000000"} for value in pricing_values)
        return ":free" in model_id.lower() or free_pricing

    def _local_weight_likely(self, model_id, model):
        text = self._text_blob(
            model_id,
            model.get("name"),
            model.get("displayName"),
            model.get("description"),
            model.get("summary"),
            model.get("tags"),
            model.get("hugging_face_id"),
            model.get("huggingFaceUrl"),
            model.get("githubUrl"),
        )
        return self._has_keyword(text, self.LOCAL_WEIGHT_KEYWORDS) or bool(model.get("hugging_face_id") or model.get("huggingFaceUrl"))

    def _canonical_model_id(self, api_model_id, model=None):
        model = model or {}
        hf_id = model.get("hugging_face_id") or model.get("huggingFaceId")
        if hf_id:
            return hf_id

        model_id = api_model_id
        if model_id.startswith("accounts/") and "/models/" in model_id:
            model_id = model_id.split("/models/", 1)[1]
        return model_id.replace(":free", "")

    def _candidate(self, source, api_model_id, model=None, display_name=None):
        model = model or {}
        canonical = self._canonical_model_id(api_model_id, model)
        route_id = f"{source}::{api_model_id}"
        candidate = {
            "id": route_id,
            "api_model_id": api_model_id,
            "canonical_model": canonical,
            "display_name": display_name or model.get("name") or model.get("displayName") or api_model_id,
            "source": source,
            "supports_vision": self._supports_vision(model),
            "local_weight_likely": self._local_weight_likely(api_model_id, model),
            "free_route": self._is_free_route(api_model_id, model),
            "provider_meta": {
                "owned_by": model.get("owned_by") or model.get("publisher") or model.get("ownedBy"),
                "providers": [
                    provider.get("provider")
                    for provider in model.get("providers", [])
                    if isinstance(provider, dict) and provider.get("provider")
                ],
                "rate_limit_tier": model.get("rate_limit_tier"),
                "context_length": (
                    model.get("context_length")
                    or model.get("contextLength")
                    or model.get("limits", {}).get("max_context_length")
                    or model.get("limits", {}).get("max_input_tokens")
                ),
            },
        }
        candidate["priority_score"] = self.priority_score(candidate)
        return candidate

    def priority_score(self, candidate):
        text = self._text_blob(
            candidate.get("api_model_id"),
            candidate.get("canonical_model"),
            candidate.get("display_name"),
            candidate.get("provider_meta"),
        )
        score = 0
        if candidate.get("supports_vision"):
            score += 40
        if candidate.get("local_weight_likely"):
            score += 25
        if candidate.get("free_route"):
            score += 20
        if self._has_keyword(text, self.OCR_STRONG_KEYWORDS):
            score += 15
        score += self.PROVIDER_BONUS.get(candidate.get("source"), 0)

        canonical = candidate.get("canonical_model", "").lower()
        if "latest" in canonical:
            score -= 3
        if "preview" in canonical or "experimental" in canonical:
            score -= 8
        if "medium" in canonical or "large" in canonical:
            score += 2
        if any(size in canonical for size in ("3b", "4b", "7b", "8b")):
            score -= 2

        return score

    def _candidate_allowed(self, candidate):
        if self.require_vision and not candidate["supports_vision"]:
            return False
        if self.require_open_weight and not candidate["local_weight_likely"]:
            return False
        if self.require_free_models and not candidate["free_route"]:
            return False
        return True

    def _limit(self, candidates, source=None):
        source_limit = self.source_model_limits.get(source)
        if source_limit and source_limit > 0:
            return candidates[:source_limit]

        if self.max_models_per_provider and self.max_models_per_provider > 0:
            return candidates[: self.max_models_per_provider]
        return candidates

    def _dedupe(self, candidates):
        seen = set()
        unique = []
        for candidate in candidates:
            key = candidate["id"]
            if key in seen:
                continue
            seen.add(key)
            unique.append(candidate)
        return unique

    def _select(self, source, models, get_id, display_name=None):
        candidates = []
        for model in models:
            model_id = get_id(model)
            if not model_id:
                continue
            text = self._text_blob(model_id, model)
            if self._is_excluded(model, text):
                continue
            if self._is_source_excluded(source, text):
                continue
            if not self._supports_chat_endpoint(source, model_id, model, text):
                continue

            candidate = self._candidate(
                source,
                model_id,
                model=model,
                display_name=display_name(model) if display_name else None,
            )
            if self._candidate_allowed(candidate):
                candidates.append(candidate)

        candidates = sorted(
            self._dedupe(candidates),
            key=lambda item: (
                -item["priority_score"],
                item["canonical_model"].lower(),
                item["source"].lower(),
            ),
        )
        return self._limit(candidates, source=source)

    def select_benchmark_candidates(self, candidates):
        max_per_provider = getattr(config, "BENCHMARK_MAX_MODELS_PER_PROVIDER", 10)
        max_total = getattr(config, "BENCHMARK_MAX_TOTAL_MODELS", 50)
        include_all_free = getattr(config, "BENCHMARK_INCLUDE_ALL_FREE_ROUTES", True)

        sorted_candidates = sorted(
            self._dedupe(candidates),
            key=lambda item: (
                -item.get("priority_score", 0),
                item["source"].lower(),
                item["canonical_model"].lower(),
            ),
        )

        selected = []
        selected_ids = set()
        provider_counts = {}

        def add(candidate):
            if candidate["id"] in selected_ids:
                return False
            candidate_text = self._text_blob(
                candidate.get("api_model_id"),
                candidate.get("canonical_model"),
                candidate.get("display_name"),
                candidate.get("provider_meta"),
            )
            if self._is_source_excluded(candidate["source"], candidate_text):
                return False
            if not self._supports_chat_endpoint(candidate["source"], candidate.get("api_model_id"), {}, candidate_text):
                return False
            if max_per_provider and provider_counts.get(candidate["source"], 0) >= max_per_provider:
                return False
            selected.append(candidate)
            selected_ids.add(candidate["id"])
            provider_counts[candidate["source"]] = provider_counts.get(candidate["source"], 0) + 1
            return True

        if include_all_free:
            for candidate in sorted_candidates:
                if candidate.get("free_route"):
                    add(candidate)

        for candidate in sorted_candidates:
            if max_total and len(selected) >= max_total:
                break
            add(candidate)

        return selected

    def find_github_models(self):
        if not self.github_token:
            return []
        try:
            headers = {
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.github_token}",
                "X-GitHub-Api-Version": "2026-03-10",
            }
            models = self._get_json("https://models.github.ai/catalog/models", headers=headers)
            return self._select(
                "GitHub",
                models,
                get_id=lambda model: model.get("id"),
                display_name=lambda model: model.get("name"),
            )
        except Exception as exc:
            print(f"GitHub model scan failed: {exc}")
            return []

    def find_groq_models(self):
        if not self.groq_key:
            return []
        try:
            headers = {"Authorization": f"Bearer {self.groq_key}", "Content-Type": "application/json"}
            data = self._get_json("https://api.groq.com/openai/v1/models", headers=headers)
            return self._select("Groq", data.get("data", []), get_id=lambda model: model.get("id"))
        except Exception as exc:
            print(f"Groq model scan failed: {exc}")
            return []

    def find_mistral_models(self):
        if not self.mistral_key:
            return []
        try:
            headers = {"Authorization": f"Bearer {self.mistral_key}"}
            data = self._get_json("https://api.mistral.ai/v1/models", headers=headers)
            return self._select("Mistral", data.get("data", []), get_id=lambda model: model.get("id"))
        except Exception as exc:
            print(f"Mistral model scan failed: {exc}")
            return []

    def find_google_models(self):
        if not self.google_key:
            return []
        try:
            if NEW_GOOGLE_GENAI_AVAILABLE:
                client = genai.Client(api_key=self.google_key)
                google_models = client.models.list()
            else:
                legacy_genai.configure(api_key=self.google_key)
                google_models = legacy_genai.list_models()

            models = []
            for model in google_models:
                methods = (
                    getattr(model, "supported_actions", None)
                    or getattr(model, "supported_generation_methods", [])
                    or []
                )
                if "generateContent" not in methods and "generate_content" not in methods:
                    continue
                model_id = getattr(model, "name", "")
                metadata = {
                    "id": model_id,
                    "name": getattr(model, "display_name", model_id),
                    "description": getattr(model, "description", ""),
                }
                if self._supports_vision(metadata) and not self._is_excluded(metadata):
                    models.append(self._candidate("Google Direct", model_id, metadata))
            return self._limit([candidate for candidate in models if self._candidate_allowed(candidate)])
        except Exception as exc:
            print(f"Google model scan failed: {exc}")
            return []

    def find_openrouter_models(self):
        try:
            headers = {}
            if self.or_key:
                headers["Authorization"] = f"Bearer {self.or_key}"
            data = self._get_json("https://openrouter.ai/api/v1/models", headers=headers)
            return self._select("OpenRouter", data.get("data", []), get_id=lambda model: model.get("id"))
        except Exception as exc:
            print(f"OpenRouter model scan failed: {exc}")
            return []

    def find_huggingface_router_models(self):
        if not self.hf_token:
            return []
        try:
            headers = {"Authorization": f"Bearer {self.hf_token}"}
            data = self._get_json("https://router.huggingface.co/v1/models", headers=headers)
            return self._select(
                "HuggingFace Router",
                data.get("data", []),
                get_id=lambda model: model.get("id"),
                display_name=lambda model: model.get("id"),
            )
        except Exception as exc:
            print(f"HuggingFace model scan failed: {exc}")
            return []

    def find_cerebras_models(self):
        try:
            data = self._get_json("https://api.cerebras.ai/public/v1/models")
            return self._select("Cerebras", data.get("data", []), get_id=lambda model: model.get("id"))
        except Exception as exc:
            print(f"Cerebras model scan failed: {exc}")
            return []

    def find_fireworks_models(self):
        if not self.fireworks_key:
            return []
        try:
            headers = {"Authorization": f"Bearer {self.fireworks_key}"}
            url = f"https://api.fireworks.ai/v1/accounts/{self.fireworks_account_id}/models?pageSize=200"
            data = self._get_json(url, headers=headers)

            def model_id(model):
                name = model.get("name")
                if not name:
                    return None
                if name.startswith("accounts/"):
                    return name
                return f"accounts/{self.fireworks_account_id}/models/{name}"

            return self._select(
                "Fireworks",
                data.get("models", []),
                get_id=model_id,
                display_name=lambda model: model.get("displayName") or model.get("name"),
            )
        except Exception as exc:
            print(f"Fireworks model scan failed: {exc}")
            return []

    def find_sambanova_models(self):
        if not self.sambanova_key:
            return []
        try:
            headers = {"Authorization": f"Bearer {self.sambanova_key}"}
            data = self._get_json("https://api.sambanova.ai/v1/models", headers=headers)
            return self._select("SambaNova", data.get("data", []), get_id=lambda model: model.get("id"))
        except Exception as exc:
            print(f"SambaNova model scan failed: {exc}")
            return []

    def find_new_ocr_models(self):
        all_candidates = []
        scanners = (
            self.find_google_models,
            self.find_github_models,
            self.find_groq_models,
            self.find_mistral_models,
            self.find_openrouter_models,
            self.find_huggingface_router_models,
            self.find_cerebras_models,
            self.find_fireworks_models,
            self.find_sambanova_models,
        )

        for scanner in scanners:
            candidates = scanner()
            all_candidates.extend(candidates)
            if candidates:
                print(f"{candidates[0]['source']}: {len(candidates)} OCR-capable model found.")

        all_candidates = self._dedupe(all_candidates)
        print(f"Total candidate models discovered: {len(all_candidates)}")
        return all_candidates
