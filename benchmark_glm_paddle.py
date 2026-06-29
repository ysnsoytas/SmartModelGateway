import argparse
import os
import random
import statistics
import sys
from datetime import datetime
from pathlib import Path

import config
from agents.benchmarks import get_benchmark, get_benchmark_meta
from agents.evaluator import Evaluator
from generate_report import write_xlsx


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


CATEGORY_LABELS = {
    "invoice": "Invoice / Receipt",
    "hand_written": "Hand Written",
    "form": "Form",
}

MODEL_SPECS = {
    "glm": {
        "model_route_id": "Z.ai::glm-ocr",
        "api_model_id": os.getenv("ZAI_GLM_OCR_MODEL", "glm-ocr"),
        "source": "Z.ai GLM-OCR",
    },
    "paddle": {
        "model_route_id": "Local::PaddleOCR",
        "api_model_id": "paddleocr",
        "source": "PaddleOCR",
    },
    "roboflow": {
        "model_route_id": "Roboflow::glm-ocr",
        "api_model_id": os.getenv("ROBOFLOW_GLM_OCR_MODEL", "glm-ocr"),
        "source": "Roboflow GLM-OCR",
    },
    "replicate": {
        "model_route_id": "Replicate::lucataco/glm-ocr",
        "api_model_id": os.getenv("REPLICATE_GLM_OCR_MODEL", "lucataco/glm-ocr"),
        "source": "Replicate GLM-OCR",
    },
    "openrouter_glm": {
        "model_route_id": "OpenRouter::z-ai/glm-4.6v",
        "api_model_id": os.getenv("OPENROUTER_GLM_OCR_MODEL", "z-ai/glm-4.6v"),
        "source": "OpenRouter",
    },
    "openrouter_ocr": {
        "model_route_id": "OpenRouter::baidu/qianfan-ocr-fast",
        "api_model_id": os.getenv("OPENROUTER_OCR_MODEL", "baidu/qianfan-ocr-fast"),
        "source": "OpenRouter",
    },
}


def mean(values, default=None):
    values = [value for value in values if isinstance(value, (int, float))]
    return round(statistics.mean(values), 2) if values else default


def truncate(value, limit=4000):
    if value is None:
        return ""
    value = str(value)
    if len(value) <= limit:
        return value
    return value[:limit] + "...[truncated]"


def tag_results(results, phase):
    for item in results:
        item["test_phase"] = phase
    return results


def has_blocking_error(results):
    for item in results:
        raw_output = str(item.get("raw_output") or "")
        if item.get("rate_limited"):
            return True
        if item.get("error_type") in {"billing_error", "dependency_missing", "permission_error"}:
            return True
        if "API Anahtari eksik" in raw_output:
            return True
        if "ROBOFLOW_API_KEY eksik" in raw_output:
            return True
        if "REPLICATE_API_TOKEN eksik" in raw_output:
            return True
    return False


def run_model_category(evaluator, model_spec, category, first_limit, random_limit):
    benchmark = get_benchmark(category)
    model_id = model_spec["model_route_id"]
    source = model_spec["source"]
    api_model_id = model_spec["api_model_id"]

    all_results = []
    first_results = []
    if first_limit:
        print(f"\n[{model_id}] {category}: first {first_limit} image")
        first_results = benchmark.run(
            evaluator,
            model_id,
            source,
            limit=first_limit,
            api_model_id=api_model_id,
            randomize_files=False,
        )
        all_results.extend(tag_results(first_results, "first_photo"))

    if has_blocking_error(first_results):
        print(f"   [!] {model_id}: blocking error detected; random phase skipped for this category.")
        return all_results

    if random_limit:
        exclude_files = [item.get("file_name") for item in first_results if item.get("file_name")]
        print(f"\n[{model_id}] {category}: random {random_limit} images")
        random_results = benchmark.run(
            evaluator,
            model_id,
            source,
            limit=random_limit,
            exclude_file_names=exclude_files,
            api_model_id=api_model_id,
            randomize_files=True,
        )
        all_results.extend(tag_results(random_results, "random_3"))

    return all_results


def summary_key(item):
    return (
        item.get("model_route_id"),
        item.get("source"),
        item.get("api_model_id"),
        item.get("prompt_category"),
        item.get("test_phase"),
    )


def build_summary_rows(results):
    rows = [[
        "Model",
        "Source",
        "API Model",
        "Category",
        "Phase",
        "Runs",
        "Average OCR Score (%)",
        "Average CER (%)",
        "Average WER (%)",
        "Average Numeric Accuracy (%)",
        "Average Input Tokens",
        "Average Output Tokens",
        "Average Total Tokens",
        "Average Latency (ms)",
        "Files",
        "Errors",
    ]]

    grouped = {}
    for item in results:
        grouped.setdefault(summary_key(item), []).append(item)

    def sort_key(group_item):
        key, items = group_item
        avg_score = mean([item.get("score") for item in items], -1)
        latency = mean([item.get("latency_ms") for item in items], 10**12)
        return (key[3] or "", key[4] or "", -(avg_score or -1), latency or 10**12, key[0] or "")

    for key, items in sorted(grouped.items(), key=sort_key):
        model, source, api_model, category, phase = key
        files = ", ".join(item.get("file_name", "") for item in items if item.get("file_name"))
        errors = [
            str(item.get("raw_output"))
            for item in items
            if item.get("response_quality") == "error" or item.get("error_type")
        ]
        rows.append([
            model,
            source,
            api_model,
            CATEGORY_LABELS.get(category, category),
            phase,
            len(items),
            mean([item.get("score") for item in items]),
            mean([item.get("cer") for item in items]),
            mean([item.get("wer") for item in items]),
            mean([item.get("numeric_accuracy") for item in items]),
            mean([item.get("input_tokens") for item in items]),
            mean([item.get("output_tokens") for item in items]),
            mean([item.get("total_tokens") for item in items]),
            mean([item.get("latency_ms") for item in items]),
            files,
            truncate(" | ".join(errors), 1200),
        ])

    return rows


def build_overall_rows(results):
    rows = [[
        "Model",
        "Source",
        "API Model",
        "Runs",
        "Average OCR Score (%)",
        "Average CER (%)",
        "Average WER (%)",
        "Average Numeric Accuracy (%)",
        "Average Total Tokens",
        "Average Latency (ms)",
    ]]

    grouped = {}
    for item in results:
        key = (item.get("model_route_id"), item.get("source"), item.get("api_model_id"))
        grouped.setdefault(key, []).append(item)

    def sort_key(group_item):
        key, items = group_item
        avg_score = mean([item.get("score") for item in items], -1)
        latency = mean([item.get("latency_ms") for item in items], 10**12)
        return (-(avg_score or -1), latency or 10**12, key[0] or "")

    for key, items in sorted(grouped.items(), key=sort_key):
        model, source, api_model = key
        rows.append([
            model,
            source,
            api_model,
            len(items),
            mean([item.get("score") for item in items]),
            mean([item.get("cer") for item in items]),
            mean([item.get("wer") for item in items]),
            mean([item.get("numeric_accuracy") for item in items]),
            mean([item.get("total_tokens") for item in items]),
            mean([item.get("latency_ms") for item in items]),
        ])

    return rows


def build_run_rows(results):
    rows = [[
        "Phase",
        "Category",
        "Model",
        "Source",
        "API Model",
        "File Name",
        "OCR Score (%)",
        "CER (%)",
        "WER (%)",
        "Numeric Accuracy (%)",
        "Latency (ms)",
        "Input Tokens",
        "Output Tokens",
        "Total Tokens",
        "Retry Count",
        "Response Quality",
        "Error Type",
        "Rate Limited",
        "Invalid Model",
        "Prompt Version",
        "Prompt Hash",
        "Raw Output / Error",
    ]]

    for item in sorted(
        results,
        key=lambda row: (
            row.get("prompt_category") or "",
            row.get("test_phase") or "",
            row.get("model_route_id") or "",
            row.get("file_name") or "",
        ),
    ):
        rows.append([
            item.get("test_phase"),
            CATEGORY_LABELS.get(item.get("prompt_category"), item.get("prompt_category")),
            item.get("model_route_id"),
            item.get("source"),
            item.get("api_model_id"),
            item.get("file_name"),
            item.get("score"),
            item.get("cer"),
            item.get("wer"),
            item.get("numeric_accuracy"),
            item.get("latency_ms"),
            item.get("input_tokens"),
            item.get("output_tokens"),
            item.get("total_tokens"),
            item.get("retry_count"),
            item.get("response_quality"),
            item.get("error_type"),
            item.get("rate_limited"),
            item.get("invalid_model"),
            item.get("prompt_version"),
            item.get("prompt_hash"),
            truncate(item.get("raw_output")),
        ])

    return rows


def build_meta_rows(categories, models, seed, first_limit, random_limit):
    rows = [
        ["Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Benchmark Mode", config.BENCHMARK_MODE],
        ["Categories", ", ".join(categories)],
        ["Models", ", ".join(models)],
        ["First Phase Limit", first_limit],
        ["Random Phase Limit", random_limit],
        ["Random Seed", seed if seed is not None else ""],
        ["Z.ai Key Env", "ZAI_API_KEY or Z_AI_API_KEY or ZHIPUAI_API_KEY"],
        ["Roboflow Key Env", "ROBOFLOW_API_KEY"],
        ["Roboflow API URL Env", "ROBOFLOW_API_URL (default tries https://infer.roboflow.com then https://serverless.roboflow.com)"],
        ["Replicate Key Env", "REPLICATE_API_TOKEN or REPLICATE_API_KEY"],
        ["Replicate Task Env", "REPLICATE_GLM_OCR_TASK (default: text)"],
        ["Replicate Max Tokens Env", "REPLICATE_GLM_OCR_MAX_NEW_TOKENS (default: 4096)"],
        ["OpenRouter GLM OCR Model Env", "OPENROUTER_GLM_OCR_MODEL (default: z-ai/glm-4.6v)"],
        ["OpenRouter OCR Model Env", "OPENROUTER_OCR_MODEL (default: baidu/qianfan-ocr-fast)"],
        ["PaddleOCR Lang Env", "PADDLEOCR_LANG (default: en)"],
    ]

    rows.append([])
    rows.append(["Category", "Prompt Version", "Prompt Hash", "Module"])
    for category in categories:
        meta = get_benchmark_meta(category)
        rows.append([
            category,
            meta["prompt_version"],
            meta["prompt_hash"],
            meta["module"],
        ])
    return rows


def write_report(output_path, results, categories, models, seed, first_limit, random_limit):
    sheets = [
        ("Overall", build_overall_rows(results)),
        ("Summary", build_summary_rows(results)),
        ("Runs", build_run_rows(results)),
        ("Meta", build_meta_rows(categories, models, seed, first_limit, random_limit)),
    ]
    try:
        write_xlsx(output_path, sheets)
    except PermissionError:
        stamped = output_path.with_name(f"{output_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{output_path.suffix}")
        write_xlsx(stamped, sheets)
        output_path = stamped
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark Z.ai GLM-OCR and local PaddleOCR on SmartModel Gateway datasets."
    )
    parser.add_argument(
        "--categories",
        nargs="*",
        choices=config.CATEGORIES,
        default=config.CATEGORIES,
        help="Categories to run. Defaults to all configured categories.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        choices=sorted(MODEL_SPECS),
        default=["openrouter_glm"],
        help="Models to run. Defaults to openrouter_glm.",
    )
    parser.add_argument("--first-limit", type=int, default=1)
    parser.add_argument("--random-limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--output",
        default=str(Path(config.BASE_DIR) / "benchmark_glm_paddle.xlsx"),
        help="Output xlsx path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    print("\n" + "=" * 60)
    print("GLM-OCR + PADDLEOCR BENCHMARK")
    print("=" * 60)
    print(f"Categories: {', '.join(args.categories)}")
    print(f"Models: {', '.join(args.models)}")
    print(f"Plan: first {args.first_limit}, then random {args.random_limit}")

    evaluator = Evaluator()
    all_results = []

    for model_key in args.models:
        model_spec = MODEL_SPECS[model_key]
        for category in args.categories:
            category_results = run_model_category(
                evaluator,
                model_spec,
                category,
                first_limit=args.first_limit,
                random_limit=args.random_limit,
            )
            all_results.extend(category_results)
            if has_blocking_error(category_results):
                print(f"   [!] {model_spec['model_route_id']}: blocking error detected; remaining categories skipped.")
                break

    output_path = write_report(
        Path(args.output),
        all_results,
        args.categories,
        args.models,
        args.seed,
        args.first_limit,
        args.random_limit,
    )

    print("\n" + "=" * 60)
    print(f"Excel raporu olusturuldu: {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
