import os
import random
import sys

import config
from agents.benchmarks import get_benchmark, get_benchmark_meta
from generate_report import write_xlsx


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


BLOCKING_PROVIDER_ERRORS = {
    "auth_error",
    "billing_error",
    "invalid_model",
    "permission_error",
    "rate_limited",
    "transient_network",
    "upstream_rate_limited",
}


def current_ocr_results(results, category):
    meta = get_benchmark_meta(category)
    return [
        item for item in results
        if item.get("benchmark_mode") == config.BENCHMARK_MODE
        and item.get("prompt_category") == category
        and item.get("prompt_version") == meta["prompt_version"]
        and item.get("prompt_hash") == meta["prompt_hash"]
    ]


def available_ocr_results(results, category):
    return [
        item for item in results
        if item.get("benchmark_mode") == config.BENCHMARK_MODE
        and item.get("prompt_category") == category
        and item.get("prompt_version") is not None
        and item.get("prompt_hash") is not None
    ]


def current_or_latest_ocr_results(results, category):
    current = current_ocr_results(results, category)
    if current:
        return current

    available = available_ocr_results(results, category)
    if not available:
        return []

    meta = get_benchmark_meta(category)
    available = [
        item for item in available
        if item.get("prompt_version") != meta["prompt_version"]
    ]
    if not available:
        return []

    latest_version = max(item.get("prompt_version") for item in available)
    latest_version_items = [
        item for item in available
        if item.get("prompt_version") == latest_version
    ]
    latest_hash = latest_version_items[-1].get("prompt_hash")
    return [
        item for item in latest_version_items
        if item.get("prompt_hash") == latest_hash
    ]


def has_positive_score(item):
    score = item.get("score") if isinstance(item, dict) else None
    return isinstance(score, (int, float)) and score > 0


def source_for_model(candidates, model_id):
    candidate = next((candidate for candidate in candidates if candidate["id"] == model_id), None)
    if candidate:
        return candidate["source"]
    if "::" in model_id:
        return model_id.split("::", 1)[0]
    return "OpenRouter"


def api_model_for_model(candidates, model_id):
    candidate = next((candidate for candidate in candidates if candidate["id"] == model_id), None)
    if candidate:
        return candidate.get("api_model_id", candidate["id"])
    if "::" in model_id:
        return model_id.split("::", 1)[1]
    return model_id


def current_candidate_ids(candidates, source=None):
    ids = set()
    for candidate in candidates or []:
        if source and candidate.get("source") != source:
            continue
        route_id = candidate.get("id")
        if route_id:
            ids.add(route_id)
        api_model_id = candidate.get("api_model_id")
        candidate_source = candidate.get("source")
        if candidate_source and api_model_id:
            ids.add(f"{candidate_source}::{api_model_id}")
    return ids


def excluded_champion_sources():
    return set(getattr(config, "CHAMPION_EXCLUDED_SOURCES", []))


def is_openrouter_model(model_id):
    return str(model_id).startswith("OpenRouter::")


def is_openrouter_free_model(model_id):
    model_key = str(model_id).lower()
    return is_openrouter_model(model_id) and (
        ":free" in model_key or model_key == "openrouter::openrouter/free"
    )


def openrouter_route_id(model_id):
    model_id = str(model_id)
    if model_id.startswith("OpenRouter::"):
        return model_id
    if "::" not in model_id:
        return f"OpenRouter::{model_id}"
    return model_id


def stale_openrouter_route_reason(candidates, model_id, source):
    if source != "OpenRouter" or not candidates:
        return None

    route_id = openrouter_route_id(model_id)
    active_routes = current_candidate_ids(candidates, source="OpenRouter")
    if route_id in active_routes:
        return None

    if route_id.endswith(":free"):
        paid_route = route_id.removesuffix(":free")
        if paid_route in active_routes:
            return "free route is not in the current OpenRouter catalog; paid route exists"

    return "route is not in the current OpenRouter catalog"


def should_skip_champion_model(model_id, source, excluded_sources, allow_paid_openrouter=False):
    if source in excluded_sources:
        return True
    return (
        getattr(config, "CHAMPION_SKIP_PAID_OPENROUTER", False)
        and is_openrouter_model(model_id)
        and not is_openrouter_free_model(model_id)
        and not allow_paid_openrouter
    )


def category_finalists(db, candidates, category):
    finalists = []
    skipped = []
    excluded_sources = excluded_champion_sources()
    selected_models = set()
    data = db._load(db.db_path)
    leaders = []
    stale_routes = []

    for model_id, categories in data.items():
        files = current_or_latest_ocr_results(categories.get(category, []), category)
        valid_files = [item for item in files if has_positive_score(item)]
        if not valid_files:
            continue

        avg_score = sum(item.get("score", 0) for item in valid_files) / len(valid_files)
        avg_latency = sum(item.get("latency_ms", 0) for item in valid_files) / len(valid_files)
        leaders.append({
            "model": model_id,
            "score": avg_score,
            "latency_ms": avg_latency,
            "runs": len(valid_files),
        })

    leaders.sort(key=lambda item: (-item["score"], item["latency_ms"], item["model"].lower()))

    for leader in leaders:
        source = source_for_model(candidates, leader["model"])
        stale_reason = stale_openrouter_route_reason(candidates, leader["model"], source)
        if stale_reason:
            stale_routes.append((leader["model"], stale_reason))
            continue

        if should_skip_champion_model(leader["model"], source, excluded_sources):
            skipped.append(leader["model"])
            continue

        finalists.append(leader)
        selected_models.add(leader["model"])
        if len(finalists) >= config.CATEGORY_FINALIST_COUNT:
            break

    free_openrouter_limit = getattr(config, "CHAMPION_OPENROUTER_FREE_FINALIST_COUNT", 0)
    free_openrouter_count = 0
    for leader in leaders:
        if free_openrouter_count >= free_openrouter_limit:
            break
        model_id = leader["model"]
        if model_id in selected_models or not is_openrouter_free_model(model_id):
            continue
        stale_reason = stale_openrouter_route_reason(candidates, model_id, "OpenRouter")
        if stale_reason:
            stale_routes.append((model_id, stale_reason))
            continue

        finalists.append(dict(leader, extra_finalist=True, display_name="OpenRouter Free"))
        selected_models.add(model_id)
        free_openrouter_count += 1

    for extra_model in getattr(config, "CHAMPION_EXTRA_MODELS", []):
        model_id = extra_model["model"]
        if model_id in selected_models:
            continue

        source = extra_model.get("source") or source_for_model(candidates, model_id)
        if should_skip_champion_model(
            model_id,
            source,
            excluded_sources,
            allow_paid_openrouter=extra_model.get("allow_paid_openrouter", True),
        ):
            skipped.append(model_id)
            continue

        existing_results = current_or_latest_ocr_results(
            db.get_model_category_results(model_id, category, is_champion=False),
            category,
        )
        valid_results = [item for item in existing_results if has_positive_score(item)]
        avg_score = None
        avg_latency = None
        if valid_results:
            avg_score = sum(item.get("score", 0) for item in valid_results) / len(valid_results)
            avg_latency = sum(item.get("latency_ms", 0) for item in valid_results) / len(valid_results)

        finalists.append({
            "model": model_id,
            "score": avg_score,
            "latency_ms": avg_latency,
            "runs": len(valid_results),
            "source": source,
            "api_model_id": extra_model.get("api_model_id") or api_model_for_model(candidates, model_id),
            "extra_finalist": True,
            "display_name": extra_model.get("display_name", model_id),
        })
        selected_models.add(model_id)

    if skipped:
        skip_reasons = []
        if excluded_sources:
            skip_reasons.append("excluded sources: " + ", ".join(sorted(excluded_sources)))
        if getattr(config, "CHAMPION_SKIP_PAID_OPENROUTER", False):
            skip_reasons.append("paid OpenRouter disabled")
        print(
            f"   {category}: {len(skipped)} finalist adayi atlandi "
            f"({'; '.join(skip_reasons)})."
        )

    if stale_routes:
        examples = ", ".join(
            f"{model_id} ({reason})"
            for model_id, reason in stale_routes[:2]
        )
        if len(stale_routes) > 2:
            examples += f", +{len(stale_routes) - 2} more"
        print(f"   {category}: {len(stale_routes)} stale OpenRouter route atlandi: {examples}.")

    return finalists


def validation_category_folder(category):
    base_dir = getattr(config, "VALIDATION_SET_DIR", "")
    if not base_dir or not os.path.isdir(base_dir):
        return None

    direct = os.path.join(base_dir, category)
    if os.path.isdir(direct):
        return direct

    category_lower = category.lower()
    for item in os.listdir(base_dir):
        candidate = os.path.join(base_dir, item)
        if os.path.isdir(candidate) and item.lower() == category_lower:
            return candidate
    return None


def validation_set_files(category, limit):
    folder = validation_category_folder(category)
    if not folder:
        return []

    files = sorted(
        file_name for file_name in os.listdir(folder)
        if file_name.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    return files[:limit] if limit else files


def category_image_files(category, exclude_file_names=None):
    img_folder = os.path.join(config.GOLDEN_DATASETS_DIR, category)
    if not os.path.exists(img_folder):
        return []

    excluded = set(exclude_file_names or [])
    return sorted(
        file_name for file_name in os.listdir(img_folder)
        if file_name.lower().endswith((".png", ".jpg", ".jpeg"))
        and file_name not in excluded
    )


def existing_validation_files(db, finalists, category):
    files = []
    for finalist in finalists:
        prev_results = db.get_model_category_results(finalist["model"], category, is_champion=True)
        validation_results = [
            item for item in current_ocr_results(prev_results, category)
            if item.get("file_selection") == "validation"
        ]
        for item in validation_results:
            file_name = item.get("file_name")
            if file_name and file_name not in files:
                files.append(file_name)
    return files


def select_validation_files(db, finalists, category, prelim_files, limit):
    fixed_validation_files = validation_set_files(category, limit)
    if fixed_validation_files:
        return fixed_validation_files

    validation_files = existing_validation_files(db, finalists, category)[:limit]
    if len(validation_files) >= limit:
        return validation_files

    excluded = set(prelim_files) | set(validation_files)
    candidates = category_image_files(category, exclude_file_names=excluded)
    remaining = limit - len(validation_files)
    validation_files.extend(random.sample(candidates, min(remaining, len(candidates))))
    return validation_files


def first_blocking_provider_error(results):
    for item in results or []:
        error_type = item.get("error_type")
        if error_type in BLOCKING_PROVIDER_ERRORS:
            return error_type
        if item.get("invalid_model"):
            return "invalid_model"
        if item.get("rate_limited"):
            return "rate_limited"
    return None


def merge_validation_results(previous_results, new_results, validation_files):
    merged_by_file = {}
    for item in previous_results or []:
        file_name = item.get("file_name")
        if file_name:
            merged_by_file[file_name] = item
    for item in new_results or []:
        file_name = item.get("file_name")
        if file_name:
            merged_by_file[file_name] = item

    return [
        merged_by_file[file_name]
        for file_name in validation_files
        if file_name in merged_by_file
    ]


def mean_score(items):
    scores = [
        item.get("score")
        for item in items
        if isinstance(item.get("score"), (int, float))
    ]
    return round(sum(scores) / len(scores), 2) if scores else None


def mean_metric(items, key):
    values = [
        item.get(key)
        for item in items
        if isinstance(item.get(key), (int, float))
    ]
    return round(sum(values) / len(values), 2) if values else None


def build_efficiency_baseline(model_items):
    total_tokens = []
    latencies = []
    for items in model_items.values():
        for item in items:
            if not isinstance(item.get("score"), (int, float)):
                continue
            if isinstance(item.get("total_tokens"), (int, float)) and item.get("total_tokens") > 0:
                total_tokens.append(item["total_tokens"])
            if isinstance(item.get("latency_ms"), (int, float)) and item.get("latency_ms") > 0:
                latencies.append(item["latency_ms"])

    if not total_tokens or not latencies:
        return None

    return {
        "avg_total_tokens": sum(total_tokens) / len(total_tokens),
        "avg_latency_ms": sum(latencies) / len(latencies),
    }


def balanced_efficiency(item, baseline):
    if not baseline:
        return None

    score = item.get("score")
    total_tokens = item.get("total_tokens")
    latency_ms = item.get("latency_ms")
    if not isinstance(score, (int, float)):
        return None

    avg_total_tokens = baseline.get("avg_total_tokens")
    avg_latency_ms = baseline.get("avg_latency_ms")
    if not avg_total_tokens or not avg_latency_ms:
        return None

    has_token_cost = isinstance(total_tokens, (int, float)) and total_tokens > 0
    has_time_cost = isinstance(latency_ms, (int, float)) and latency_ms > 0
    if not has_token_cost and not has_time_cost:
        return None

    token_cost = total_tokens / avg_total_tokens if has_token_cost else 1.0
    time_cost = latency_ms / avg_latency_ms if has_time_cost else 1.0
    combined_cost = (token_cost + time_cost) / 2
    if combined_cost <= 0:
        return None

    quality = (score / 100) ** 2
    return round(quality / combined_cost, 6)


def mean_balanced_efficiency(items, baseline):
    values = [
        value for value in (balanced_efficiency(item, baseline) for item in items)
        if isinstance(value, (int, float))
    ]
    return round(sum(values) / len(values), 6) if values else None


def validation_score_rows(category, champion_data, finalist_models=None):
    finalist_models = set(finalist_models or [])
    validation_files = validation_set_files(category, config.CATEGORY_VALIDATION_LIMIT)
    if not validation_files:
        file_set = set()
        for sections in champion_data.values():
            for item in current_ocr_results(sections.get(category, []), category):
                if item.get("file_selection") == "validation" and item.get("file_name"):
                    file_set.add(item["file_name"])
        validation_files = sorted(file_set)

    header = [
        "Category",
        "Model",
        "Source",
        "Average OCR Score (%)",
        "Average Balanced Efficiency",
        "Validation Runs",
    ]
    for index, file_name in enumerate(validation_files, 1):
        header.extend([
            f"Photo {index} File",
            f"Photo {index} OCR Score (%)",
            f"Photo {index} CER (%)",
            f"Photo {index} WER (%)",
            f"Photo {index} Numeric Accuracy (%)",
            f"Photo {index} Input Tokens",
            f"Photo {index} Output Tokens",
            f"Photo {index} Total Tokens",
            f"Photo {index} Balanced Efficiency",
            f"Photo {index} Latency (ms)",
            f"Photo {index} Response Quality",
            f"Photo {index} Error Type",
            f"Photo {index} Rate Limited",
            f"Photo {index} Invalid Model",
        ])

    model_items = {}
    for model_id, sections in sorted(champion_data.items(), key=lambda item: item[0].lower()):
        if finalist_models and model_id not in finalist_models:
            continue

        items = [
            item for item in current_ocr_results(sections.get(category, []), category)
            if item.get("file_selection") == "validation"
        ]
        if not items:
            continue

        model_items[model_id] = items

    baseline = build_efficiency_baseline(model_items)

    rows = [header]
    for model_id, items in model_items.items():

        by_file = {item.get("file_name"): item for item in items if item.get("file_name")}
        row = [
            category,
            model_id,
            next((item.get("source") for item in items if item.get("source")), ""),
            mean_score(items),
            mean_balanced_efficiency(items, baseline),
            len(items),
        ]
        for file_name in validation_files:
            item = by_file.get(file_name, {})
            row.extend([
                file_name,
                item.get("score"),
                item.get("cer"),
                item.get("wer"),
                item.get("numeric_accuracy"),
                item.get("input_tokens"),
                item.get("output_tokens"),
                item.get("total_tokens"),
                balanced_efficiency(item, baseline),
                item.get("latency_ms"),
                item.get("response_quality") or "",
                item.get("error_type") or "",
                item.get("rate_limited"),
                item.get("invalid_model"),
            ])
        rows.append(row)

    return rows


def write_validation_score_excel(db, finalist_models_by_category=None):
    champion_data = db._load(db.champion_db_path)
    if not champion_data:
        print("Validation skor Excel'i icin champion sonucu yok.")
        return None

    if finalist_models_by_category is None:
        finalist_models_by_category = {
            category: [
                finalist["model"]
                for finalist in category_finalists(db, [], category)
            ]
            for category in config.CATEGORIES
        }

    sheets = []
    all_rows = None
    for category in config.CATEGORIES:
        rows = validation_score_rows(
            category,
            champion_data,
            (finalist_models_by_category or {}).get(category),
        )
        sheets.append((category[:31], rows))
        if all_rows is None:
            all_rows = [rows[0]]
        all_rows.extend(rows[1:])

    output_path = os.path.join(config.BASE_DIR, "champion_validation_scores.xlsx")
    try:
        write_xlsx(output_path, [("All Scores", all_rows)] + sheets)
    except PermissionError:
        output_path = os.path.join(config.BASE_DIR, "champion_validation_scores_new.xlsx")
        write_xlsx(output_path, [("All Scores", all_rows)] + sheets)

    print(f"\nValidation skor Excel'i olusturuldu: {output_path}")
    return output_path


def run_category_finalist_validation(evaluator, db, candidates=None):
    candidates = candidates or []
    blocked_models = {}
    finalist_models_by_category = {}
    print("\nKategori finalistleri ortak validation seti ile sinaniyor...")

    for category in config.CATEGORIES:
        benchmark = get_benchmark(category)
        finalists = category_finalists(db, candidates, category)
        finalist_models_by_category[category] = [
            finalist["model"] for finalist in finalists
        ]
        validation_image_folder = validation_category_folder(category)

        if not finalists:
            print(f"   {category}: henuz yeterli veri yok.")
            continue

        prelim_files = set()
        for finalist in finalists:
            prelim_results = current_ocr_results(
                db.get_model_category_results(finalist["model"], category, is_champion=False),
                category,
            )
            prelim_files.update(item["file_name"] for item in prelim_results if item.get("file_name"))

        validation_files = select_validation_files(
            db,
            finalists,
            category,
            prelim_files,
            config.CATEGORY_VALIDATION_LIMIT,
        )

        if not validation_files:
            print(f"   {category}: validation icin uygun dosya yok.")
            continue

        print(
            f"   {category}: {len(finalists)} aday, ortak "
            f"{len(validation_files)} validation gorselinde test ediliyor."
        )
        print(f"   validation files: {', '.join(validation_files)}")

        for finalist in finalists:
            finalist_model = finalist["model"]
            finalist_score = finalist["score"]
            finalist_source = finalist.get("source") or source_for_model(candidates, finalist_model)
            finalist_api_model = finalist.get("api_model_id") or api_model_for_model(candidates, finalist_model)

            if finalist_model in blocked_models:
                print(
                    f"   {category}: {finalist_model} atlandi; "
                    f"bu calistirmada {blocked_models[finalist_model]} hatasina takildi."
                )
                continue

            prev_champ_res = db.get_model_category_results(finalist_model, category, is_champion=True)
            resume_validation_res = [
                item for item in current_ocr_results(prev_champ_res, category)
                if item.get("file_selection") == "validation"
                and item.get("file_name") in validation_files
            ]

            completed_files = {
                item.get("file_name")
                for item in resume_validation_res
                if has_positive_score(item)
            }

            if len(completed_files) >= len(validation_files):
                print(f"   {category}: {finalist_model} validation zaten tamamlanmis.")
                continue

            print(
                f"   {category}: finalist {finalist_model} "
                f"(prelim: {finalist_score:.2f}%) validation testine giriyor."
                if isinstance(finalist_score, (int, float))
                else f"   {category}: ekstra finalist {finalist_model} validation testine giriyor."
            )

            champ_results = benchmark.run(
                evaluator,
                finalist_model,
                finalist_source,
                limit=len(validation_files),
                previous_results=resume_validation_res,
                api_model_id=finalist_api_model,
                file_names=validation_files,
                image_folder=validation_image_folder,
            )

            if champ_results:
                merged_results = merge_validation_results(
                    resume_validation_res,
                    champ_results,
                    validation_files,
                )
                db.save_champion_result(finalist_model, category, merged_results)

                blocking_error = first_blocking_provider_error(champ_results)
                if blocking_error:
                    blocked_models[finalist_model] = blocking_error
                    print(
                        f"   {category}: {finalist_model} {blocking_error} verdi; "
                        "bu calistirmada ayni model tekrar denenmeyecek."
                    )
            else:
                print(f"   {category}: {finalist_model} validation testi basarisiz veya uygun dosya yok.")

    return finalist_models_by_category


def main():
    from agents.evaluator import Evaluator
    from agents.scout import Scout
    from core.database import Database

    scout = Scout()
    candidates = scout.find_new_ocr_models()
    evaluator = Evaluator()
    db = Database()

    finalist_models_by_category = run_category_finalist_validation(evaluator, db, candidates)
    write_validation_score_excel(db, finalist_models_by_category)

    print("\nAnaliz icin: python analyze_results.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
