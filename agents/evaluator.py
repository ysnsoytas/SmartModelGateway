import json
import os
import random
import re
import unicodedata
from collections import Counter
from datetime import datetime

import config
from agents.benchmarks import get_benchmark_meta, get_benchmark_prompt, get_fallback_prompt
from core.api_client import APIClient


class Evaluator:
    TECHNICAL_KEYS = {
        "box",
        "boxes",
        "bbox",
        "bounding_box",
        "coords",
        "coordinates",
        "confidence",
        "confidence_level",
        "detected_language",
        "document_type",
        "file_id",
        "form",
        "height",
        "id",
        "image_size",
        "label",
        "layout_description",
        "linking",
        "location",
        "metadata",
        "ocr_id",
        "page",
        "points",
        "polygon",
        "raw_text_summary",
        "width",
        "x",
        "x1",
        "x2",
        "y",
        "y1",
        "y2",
    }

    REFUSAL_KEYWORDS = (
        "i cannot",
        "i can't",
        "sorry",
        "as an ai",
        "unable to process",
        "cannot assist",
        "can't assist",
        "i am unable",
    )

    def __init__(self):
        self.client = APIClient()

        self.aggressive_fallback_prompt = (
            "Extract the visible text and data from the image according to the task. "
            "Do not refuse and do not summarize."
        )

    def get_category_prompt(self, category):
        return get_benchmark_prompt(category)

    def clean_model_output(self, text):
        if not isinstance(text, str):
            return "" if text is None else str(text)

        text = text.strip()
        fenced = re.fullmatch(r"```(?:\w+)?\s*([\s\S]*?)\s*```", text)
        if fenced:
            return fenced.group(1).strip()
        return text

    def extract_json_from_text(self, text):
        if not isinstance(text, str):
            return text

        text = text.strip()
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            return match.group(1).strip()

        match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
        if match:
            return match.group(1).strip()

        return text

    def is_valid_json(self, text):
        try:
            json.loads(self.extract_json_from_text(text))
            return True
        except Exception:
            return False

    def _is_technical_key(self, key):
        return str(key).lower() in self.TECHNICAL_KEYS

    def _string_from_scalar(self, value):
        if value is None:
            return ""
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value).strip()

    def _append_text(self, value, lines, key=None):
        value = self._string_from_scalar(value)
        if not value:
            return

        transcription_matches = re.findall(r"transcriptions:\s*\[u?'(.*?)'\]", value)
        if transcription_matches:
            for match in transcription_matches:
                if match and match != "#":
                    lines.append(match)
            return

        if key and not self._is_technical_key(key):
            lines.append(f"{key} {value}")
        else:
            lines.append(value)

    def _format_row(self, row):
        if isinstance(row, (list, tuple)):
            return " ".join(self._string_from_scalar(cell) for cell in row if self._string_from_scalar(cell))
        return self._string_from_scalar(row)

    def _flatten_table(self, obj, lines):
        headers = obj.get("headers")
        rows = obj.get("rows")

        if isinstance(headers, list):
            header_line = self._format_row(headers)
            if header_line:
                lines.append(header_line)

        if isinstance(rows, list):
            for row in rows:
                row_line = self._format_row(row)
                if row_line:
                    lines.append(row_line)

    def _flatten_value(self, obj, lines, parent_key=None):
        if obj is None:
            return

        if isinstance(obj, dict):
            if "headers" in obj and "rows" in obj:
                self._flatten_table(obj, lines)
                return

            if isinstance(obj.get("text"), str):
                self._append_text(obj["text"], lines)
                return

            for key, value in obj.items():
                if self._is_technical_key(key):
                    continue

                if isinstance(value, (dict, list)):
                    self._flatten_value(value, lines, parent_key=key)
                else:
                    self._append_text(value, lines, key=key)
            return

        if isinstance(obj, list):
            if all(not isinstance(item, (dict, list)) for item in obj):
                line = self._format_row(obj)
                if line:
                    if parent_key and parent_key not in {"headers", "rows"}:
                        lines.append(f"{parent_key} {line}")
                    else:
                        lines.append(line)
                return

            for item in obj:
                self._flatten_value(item, lines, parent_key=parent_key)
            return

        self._append_text(obj, lines, key=parent_key)

    def flatten_ground_truth(self, ground_truth):
        lines = []

        if isinstance(ground_truth, dict):
            for preferred_key in ("form", "ocr_boxes", "lines", "words"):
                preferred_value = ground_truth.get(preferred_key)
                if isinstance(preferred_value, list) and preferred_value:
                    self._flatten_value(preferred_value, lines)
                    return "\n".join(lines)

        self._flatten_value(ground_truth, lines)
        return "\n".join(lines)

    def prediction_to_text(self, prediction_raw):
        clean_prediction = self.clean_model_output(prediction_raw)
        json_candidate = self.extract_json_from_text(clean_prediction)

        try:
            parsed = json.loads(json_candidate)
            return self.flatten_ground_truth(parsed)
        except Exception:
            return clean_prediction

    def _normalize_dates(self, text):
        def build_date(year, month, day):
            try:
                return datetime(int(year), int(month), int(day)).strftime("%Y-%m-%d")
            except ValueError:
                return None

        def ymd(match):
            normalized = build_date(match.group(1), match.group(2), match.group(3))
            return normalized or match.group(0)

        def dmy(match):
            normalized = build_date(match.group(3), match.group(2), match.group(1))
            return normalized or match.group(0)

        text = re.sub(r"\b(\d{4})[./-](\d{1,2})[./-](\d{1,2})\b", ymd, text)
        text = re.sub(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b", dmy, text)
        return text

    def _normalize_number_token(self, match):
        token = match.group(0)
        sign = ""
        if token.startswith(("+", "-")):
            sign, token = token[0], token[1:]

        if "." in token and "," in token:
            decimal_sep = "," if token.rfind(",") > token.rfind(".") else "."
            thousands_sep = "." if decimal_sep == "," else ","
            token = token.replace(thousands_sep, "")
            token = token.replace(decimal_sep, ".")
        elif "," in token:
            parts = token.split(",")
            if len(parts) > 1 and len(parts[-1]) == 3:
                token = "".join(parts)
            else:
                token = token.replace(",", ".")
        elif token.count(".") > 1:
            token = token.replace(".", "")
        elif "." in token:
            parts = token.split(".")
            if len(parts) > 1 and len(parts[-1]) == 3 and len(parts[0]) <= 3:
                token = "".join(parts)

        if "." in token:
            integer, decimal = token.split(".", 1)
            decimal = decimal.rstrip("0")
            token = integer if not decimal else f"{integer}.{decimal}"

        return sign + token

    def normalize_text(self, text):
        text = unicodedata.normalize("NFKC", self._string_from_scalar(text))
        text = text.replace("\r", "\n")
        text = self._normalize_dates(text)
        text = re.sub("[\\$\\u20ac\\u00a3\\u20ba\\u00a5]\\s*", " ", text)
        text = re.sub(
            r"(?<![\w-])[+-]?(?:\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,]\d+)?(?![\w-])",
            self._normalize_number_token,
            text,
        )
        text = text.lower()
        text = text.replace("_", " ")
        text = re.sub(r"[:;()\[\]{}<>\"'`|]", " ", text)
        text = re.sub(r"[^\w\s.\-]", " ", text, flags=re.UNICODE)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def edit_distance(self, expected, actual):
        if expected == actual:
            return 0
        if not expected:
            return len(actual)
        if not actual:
            return len(expected)

        previous = list(range(len(actual) + 1))
        for i, expected_char in enumerate(expected, 1):
            current = [i]
            for j, actual_char in enumerate(actual, 1):
                insert_cost = current[j - 1] + 1
                delete_cost = previous[j] + 1
                replace_cost = previous[j - 1] + (expected_char != actual_char)
                current.append(min(insert_cost, delete_cost, replace_cost))
            previous = current
        return previous[-1]

    def error_rate(self, expected, actual):
        if not expected:
            return 0.0 if not actual else 100.0

        distance = self.edit_distance(expected, actual)
        return round((distance / len(expected)) * 100, 2)

    def extract_numbers(self, text):
        return re.findall(r"(?<![\w-])[+-]?\d+(?:\.\d+)?(?![\w-])", text)

    def numeric_accuracy(self, expected_text, actual_text):
        expected_numbers = self.extract_numbers(expected_text)
        actual_numbers = self.extract_numbers(actual_text)

        if not expected_numbers:
            return 100.0 if not actual_numbers else 0.0

        expected_counts = Counter(expected_numbers)
        actual_counts = Counter(actual_numbers)
        matched = sum((expected_counts & actual_counts).values())
        return round((matched / sum(expected_counts.values())) * 100, 2)

    def calculate_metrics(self, prediction_raw, ground_truth):
        gt_text = self.flatten_ground_truth(ground_truth)
        pred_text = self.prediction_to_text(prediction_raw)

        gt_canonical = self.normalize_text(gt_text)
        pred_canonical = self.normalize_text(pred_text)

        cer = self.error_rate(gt_canonical, pred_canonical)
        wer = self.error_rate(gt_canonical.split(), pred_canonical.split())
        numeric_acc = self.numeric_accuracy(gt_canonical, pred_canonical)

        cer_accuracy = max(0.0, 100.0 - cer)

        return {
            "score": round(cer_accuracy, 2),
            "cer": cer,
            "wer": wer,
            "numeric_accuracy": numeric_acc,
            "canonical_ground_truth": gt_canonical,
            "canonical_prediction": pred_canonical,
        }

    def _select_files(self, all_files, limit=None, previous_results=None, randomize_files=False):
        if not limit:
            return all_files

        if not randomize_files:
            return all_files[:limit]

        completed_files = []
        available_files = set(all_files)
        for result in previous_results or []:
            file_name = result.get("file_name")
            score = result.get("score")
            if (
                file_name in available_files
                and isinstance(score, (int, float))
                and score > 0
                and file_name not in completed_files
            ):
                completed_files.append(file_name)

        completed_files = completed_files[:limit]
        remaining_limit = limit - len(completed_files)
        remaining_files = [file_name for file_name in all_files if file_name not in completed_files]
        sampled_files = random.sample(remaining_files, min(remaining_limit, len(remaining_files)))
        return completed_files + sampled_files

    def run_test(
        self,
        model_id,
        source,
        category,
        limit=None,
        previous_results=None,
        exclude_file_names=None,
        api_model_id=None,
        randomize_files=False,
        file_names=None,
        image_folder=None,
    ):
        img_folder = image_folder or os.path.join(config.GOLDEN_DATASETS_DIR, category)
        ans_folder = os.path.join(config.ANSWERS_DIR, category)
        test_results = []
        request_model_id = api_model_id or model_id

        if not os.path.exists(img_folder):
            print(f"Folder not found: {img_folder}")
            return []

        excluded = set(exclude_file_names or [])
        all_files = sorted(
            f for f in os.listdir(img_folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg")) and f not in excluded
        )
        if file_names:
            allowed_files = set(all_files)
            files = [file_name for file_name in file_names if file_name in allowed_files]
        else:
            files = self._select_files(
                all_files,
                limit=limit,
                previous_results=previous_results,
                randomize_files=randomize_files,
            )

        selection_mode = "validation" if file_names else "random" if randomize_files and limit else "ordered"
        print(f"\n{category.upper()} | {model_id} ({source}) | Scanning {len(files)} files ({selection_mode})...")

        for i, file_name in enumerate(files, 1):
            img_path = os.path.join(img_folder, file_name)
            ans_path = os.path.join(ans_folder, os.path.splitext(file_name)[0] + ".json")

            if not os.path.exists(ans_path):
                continue

            with open(ans_path, "r", encoding="utf-8") as f:
                ground_truth = json.load(f)

            if previous_results:
                old_res = next((r for r in previous_results if r["file_name"] == file_name), None)
                old_score = old_res.get("score") if old_res else None
                if old_res and isinstance(old_score, (int, float)) and old_score > 0:
                    print(f"   [{i}/{len(files)}] {file_name} | Skipped (Score: {old_res['score']}%)")
                    test_results.append(old_res)
                    continue

            print(f"   [{i}/{len(files)}] {file_name} | Processing...", end="\r")

            combined_prompt = self.get_category_prompt(category)
            benchmark_meta = get_benchmark_meta(category)
            fallback_prompt = get_fallback_prompt(category)

            api_result = self.client.send_request(
                request_model_id,
                source,
                combined_prompt,
                img_path,
                fallback_prompt=fallback_prompt or self.aggressive_fallback_prompt,
            )

            content = self.clean_model_output(api_result.get("content"))
            error = api_result.get("error")
            latency = api_result.get("latency_ms", 0)
            tokens = api_result.get("total_tokens", 0)
            input_tokens = api_result.get("input_tokens", 0)
            output_tokens = api_result.get("output_tokens", 0)
            retries = api_result.get("retry_count", 0)
            rate_limited = api_result.get("rate_limited", False)
            invalid_model = api_result.get("invalid_model", False)
            error_type = api_result.get("error_type")

            if error or rate_limited:
                gt_text = self.flatten_ground_truth(ground_truth)
                metrics = {
                    "score": None,
                    "cer": None,
                    "wer": None,
                    "numeric_accuracy": None,
                    "canonical_ground_truth": self.normalize_text(gt_text),
                    "canonical_prediction": "",
                }
            else:
                metrics = self.calculate_metrics(content, ground_truth)

            score = metrics["score"]
            has_score = isinstance(score, (int, float))
            efficiency_score = round(score / input_tokens, 6) if has_score and input_tokens else None
            efficiency_per_1k_input_tokens = round(score * 1000 / input_tokens, 2) if has_score and input_tokens else None
            refused = bool(content and any(kw in content.lower() for kw in self.REFUSAL_KEYWORDS))
            json_valid = self.is_valid_json(content)

            if error or rate_limited:
                quality = "api_error"
            elif refused:
                quality = "refusal"
            elif score >= 85:
                quality = "success"
            elif score > 0:
                quality = "partial"
            else:
                quality = "error"

            if has_score:
                status = "OK" if score >= 85 else "PART" if score > 0 else "FAIL"
                score_display = f"{score:>5.2f}%"
                cer_display = f"{metrics['cer']:>5.2f}%"
                numeric_display = f"{metrics['numeric_accuracy']:>5.2f}%"
            else:
                status = "APIERR"
                score_display = "  N/A "
                cer_display = "  N/A "
                numeric_display = "  N/A "

            print(
                f"   [{i}/{len(files)}] {file_name:<15} | "
                f"OCR: {score_display} | CER: {cer_display} | "
                f"NUM: {numeric_display} | {latency/1000:>4.1f}s | {status}"
            )
            if error:
                print(f"   [!] API error: {error[:220]}")

            test_results.append(
                {
                    "file_name": file_name,
                    "model_route_id": model_id,
                    "api_model_id": request_model_id,
                    "source": source,
                    "score": score,
                    "raw_output": content or error,
                    "latency_ms": latency,
                    "total_tokens": tokens,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "efficiency_score": efficiency_score,
                    "efficiency_per_1k_input_tokens": efficiency_per_1k_input_tokens,
                    "retry_count": retries,
                    "json_valid": json_valid,
                    "response_quality": quality,
                    "rate_limited": rate_limited,
                    "invalid_model": invalid_model,
                    "error_type": error_type,
                    "benchmark_mode": getattr(config, "BENCHMARK_MODE", "category_prompt_benchmark"),
                    "file_selection": selection_mode,
                    "prompt_version": benchmark_meta["prompt_version"],
                    "prompt_hash": benchmark_meta["prompt_hash"],
                    "prompt_category": category,
                    "benchmark_display_name": benchmark_meta["display_name"],
                    "benchmark_module": benchmark_meta["module"],
                    "cer": metrics["cer"],
                    "wer": metrics["wer"],
                    "numeric_accuracy": metrics["numeric_accuracy"],
                    "canonical_ground_truth": metrics["canonical_ground_truth"],
                    "canonical_prediction": metrics["canonical_prediction"],
                }
            )

            if rate_limited:
                print(f"   [!] Rate limit reached for {model_id}; stopping this category.")
                break
            if error_type in {"auth_error", "billing_error", "permission_error"}:
                print(f"   [!] Provider blocked by {error_type}; stopping this category.")
                break
            if error_type == "transient_network":
                print("   [!] Transient network error; stopping this category to avoid repeated timeouts.")
                break
            if invalid_model:
                print(f"   [!] Invalid model for {source}; skipping remaining files in this category.")
                break

        return test_results
