import json
import pathlib
import statistics

import config


file_path = pathlib.Path(config.DATABASE_FILE)
with open(file_path, "r", encoding="utf-8") as f:
    data = json.load(f)

rows = []
for model, sections in data.items():
    best = {category: "-" for category in config.CATEGORIES}
    all_latencies = []
    all_tokens = []
    all_retries = []
    run_counts = {category: 0 for category in config.CATEGORIES}

    for category in config.CATEGORIES:
        items = sections.get(category, [])
        if not isinstance(items, list) or not items:
            continue

        scores = [item.get("score") for item in items if isinstance(item.get("score"), (int, float))]
        if scores:
            best[category] = max(scores)

        for item in items:
            if isinstance(item.get("latency_ms"), (int, float)):
                all_latencies.append(item["latency_ms"])
            if isinstance(item.get("total_tokens"), (int, float)):
                all_tokens.append(item["total_tokens"])
            if isinstance(item.get("retry_count"), int):
                all_retries.append(item["retry_count"])
            run_counts[category] += 1

    avg_latency = round(statistics.mean(all_latencies), 1) if all_latencies else "-"
    avg_tokens = round(statistics.mean(all_tokens), 1) if all_tokens else "-"
    avg_retries = round(statistics.mean(all_retries), 2) if all_retries else "-"
    rows.append((
        model,
        *[best[category] for category in config.CATEGORIES],
        sum(run_counts.values()),
        avg_latency,
        avg_tokens,
        avg_retries,
    ))

header = ["Model", *config.CATEGORIES, "Runs", "Avg Latency (ms)", "Avg Tokens", "Avg Retry Count"]
lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
for row in rows:
    lines.append("| " + " | ".join(str(value) for value in row) + " |")

out_path = pathlib.Path(config.BASE_DIR) / "benchmark_full_table.md"
out_path.write_text("\n".join(lines), encoding="utf-8")
print("Full table written to", out_path)
