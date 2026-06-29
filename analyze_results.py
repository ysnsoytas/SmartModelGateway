import json
import os
import statistics
import sys

import config
from agents.benchmarks import get_benchmark_meta


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def mean(values, default=None):
    values = [value for value in values if isinstance(value, (int, float))]
    return statistics.mean(values) if values else default


def current_items(category, files):
    meta = get_benchmark_meta(category)
    return [
        item for item in files
        if item.get("benchmark_mode") == config.BENCHMARK_MODE
        and item.get("prompt_category") == category
        and item.get("prompt_version") == meta["prompt_version"]
        and item.get("prompt_hash") == meta["prompt_hash"]
    ]


def available_items(category, files):
    return [
        item for item in files
        if item.get("benchmark_mode") == config.BENCHMARK_MODE
        and item.get("prompt_category") == category
        and item.get("prompt_version") is not None
        and item.get("prompt_hash") is not None
    ]


def report_items(category, files):
    current = current_items(category, files)
    if current:
        return current

    candidates = available_items(category, files)
    if not candidates:
        return []

    latest_version = max(item.get("prompt_version") for item in candidates)
    latest_version_items = [item for item in candidates if item.get("prompt_version") == latest_version]
    latest_hash = max(item.get("prompt_hash") for item in latest_version_items)
    return [item for item in latest_version_items if item.get("prompt_hash") == latest_hash]


def summarize_items(items):
    return {
        "runs": len(items),
        "score": mean([item.get("score") for item in items]),
        "cer": mean([item.get("cer") for item in items]),
        "wer": mean([item.get("wer") for item in items]),
        "numeric_accuracy": mean([item.get("numeric_accuracy") for item in items]),
        "input_tokens": mean([item.get("input_tokens") for item in items]),
        "output_tokens": mean([item.get("output_tokens") for item in items]),
        "tokens": mean([item.get("total_tokens") for item in items]),
        "efficiency_score": mean([item.get("efficiency_score") for item in items]),
        "efficiency_per_1k_input_tokens": mean([item.get("efficiency_per_1k_input_tokens") for item in items]),
        "latency_ms": mean([item.get("latency_ms") for item in items]),
    }


def fmt(value, suffix="", digits=2):
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}{suffix}"


def rank_category_candidates(candidates):
    def sort_key(item):
        score = item["score"] if isinstance(item["score"], (int, float)) else -1
        latency = item["latency_ms"] if isinstance(item["latency_ms"], (int, float)) else float("inf")
        return (-score, latency, item["model"].lower())

    ranked = []
    for rank, item in enumerate(sorted(candidates, key=sort_key), 1):
        ranked_item = dict(item)
        ranked_item["rank"] = rank
        ranked.append(ranked_item)
    return ranked


def sonuclari_analiz_et():
    if not os.path.exists(config.DATABASE_FILE):
        print("'model_results.json' bulunamadi. Once main.py calistir.")
        return

    with open(config.DATABASE_FILE, "r", encoding="utf-8") as f:
        results = json.load(f)

    print("\n" + "=" * 72)
    print("CATEGORY PROMPT BENCHMARK")
    print("=" * 72)

    model_summaries = []

    for model_id, categories in results.items():
        all_valid_items = []
        category_breakdown = {}

        for category in config.CATEGORIES:
            items = report_items(category, categories.get(category, []))
            summary = summarize_items(items)
            summary["prompt_version"] = items[0].get("prompt_version") if items else None
            category_breakdown[category] = summary
            all_valid_items.extend(items)

        if not all_valid_items:
            continue

        overall = summarize_items(all_valid_items)
        model_summaries.append({
            "model": model_id,
            "average": overall,
            "categories": category_breakdown,
        })

    model_summaries = sorted(model_summaries, key=lambda row: row["model"].lower())

    for index, row in enumerate(model_summaries, 1):
        average = row["average"]
        print(f"\n[{index:>2}] {row['model']}")
        print(f"     Avg OCR         : {fmt(average['score'], '%')}")
        print(f"     CER / WER       : {fmt(average['cer'], '%')} / {fmt(average['wer'], '%')}")
        print(f"     Numeric Acc.    : {fmt(average['numeric_accuracy'], '%')}")
        print(f"     Input Tokens    : {fmt(average['input_tokens'], '', 0)}")
        print(f"     Avg Tokens      : {fmt(average['tokens'], '', 0)}")
        print(f"     Efficiency      : {fmt(average['efficiency_score'], '', 6)} ({fmt(average['efficiency_per_1k_input_tokens'])}/1K input)")
        print(f"     Avg Latency     : {fmt((average['latency_ms'] or 0) / 1000, 's') if average['latency_ms'] else 'N/A'}")

        category_line = []
        for category in config.CATEGORIES:
            summary = row["categories"][category]
            category_line.append(f"{category}={fmt(summary['score'], '%')}")
        print("     Categories      : " + " | ".join(category_line))

    category_champions = {}
    category_rankings = {}
    print("\n" + "-" * 72)
    print("CATEGORY RANKINGS")
    print("-" * 72)

    for category in config.CATEGORIES:
        candidates = []
        for row in model_summaries:
            summary = row["categories"][category]
            if summary["score"] is not None:
                candidates.append({
                    "model": row["model"],
                    "prompt_version": summary["prompt_version"],
                    "score": summary["score"],
                    "efficiency_score": summary["efficiency_score"],
                    "efficiency_per_1k_input_tokens": summary["efficiency_per_1k_input_tokens"],
                    "latency_ms": summary["latency_ms"],
                })

        if candidates:
            ranked_candidates = rank_category_candidates(candidates)
            winner = ranked_candidates[0]
            category_champions[category] = winner
            category_rankings[category] = ranked_candidates
            print(
                f"{category:<15}: #{winner['rank']} {winner['model']} "
                f"({winner['score']:.2f}%, pv{winner['prompt_version']})"
            )
            for item in ranked_candidates[1:]:
                print(
                    f"{'':<15}  #{item['rank']} {item['model']} "
                    f"({item['score']:.2f}%, pv{item['prompt_version']})"
                )
        else:
            category_rankings[category] = []
            print(f"{category:<15}: henuz veri yok")

    output_data = {
        "benchmark_mode": config.BENCHMARK_MODE,
        "category_prompt_versions": {
            category: get_benchmark_meta(category)["prompt_version"]
            for category in config.CATEGORIES
        },
        "category_prompt_hashes": {
            category: get_benchmark_meta(category)["prompt_hash"]
            for category in config.CATEGORIES
        },
        "category_champions": category_champions,
        "category_rankings": category_rankings,
        "model_summaries": model_summaries,
    }

    with open("best_performers.json", "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("Ozet best_performers.json dosyasina kaydedildi.")


if __name__ == "__main__":
    sonuclari_analiz_et()
