import sys

import config
from agents.benchmarks import get_benchmark
from agents.evaluator import Evaluator
from agents.scout import Scout
from core.database import Database
from finalist_validation import current_ocr_results


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def has_blocking_provider_error(results):
    blocking_error_types = {"auth_error", "billing_error", "permission_error", "transient_network"}
    return any(item.get("error_type") in blocking_error_types for item in results or [])


def has_positive_score(item):
    score = item.get("score") if isinstance(item, dict) else None
    return isinstance(score, (int, float)) and score > 0


def main():
    print("\n" + "=" * 60)
    print("SMARTMODEL GATEWAY: OCR BENCHMARK")
    print("=" * 60)

    scout = Scout()
    evaluator = Evaluator()
    db = Database()

    candidates = scout.find_new_ocr_models()
    if not candidates:
        print("Model bulunamadi.")
        return

    benchmark_candidates = scout.select_benchmark_candidates(candidates)
    if not benchmark_candidates:
        print("Benchmark kuyrugu icin uygun model bulunamadi.")
        return

    buckets = {}
    for candidate in benchmark_candidates:
        buckets.setdefault(candidate["source"], []).append(candidate)

    sources = list(buckets.keys())
    ordered_candidates = []
    max_len = max(len(items) for items in buckets.values())

    for i in range(max_len):
        for source in sources:
            if i < len(buckets[source]):
                ordered_candidates.append(buckets[source][i])

    print(
        f"{len(candidates)} aday kesfedildi. "
        f"{len(ordered_candidates)} model test edilecek. Kaynak harmanlama aktif."
    )

    for candidate in ordered_candidates:
        model_id = candidate["id"]
        api_model_id = candidate.get("api_model_id", model_id)
        source = candidate["source"]

        print(f"\nSiradaki model: {model_id} ({source} -> {api_model_id})")

        for category in config.CATEGORIES:
            benchmark = get_benchmark(category)
            prev_res = db.get_model_category_results(model_id, category, is_champion=False)
            resume_res = current_ocr_results(prev_res, category)

            if resume_res and all(has_positive_score(item) for item in resume_res):
                if config.PRELIM_LIMIT_PER_CATEGORY and len(resume_res) >= config.PRELIM_LIMIT_PER_CATEGORY:
                    print(f"   {category} kategorisi zaten tamamlanmis.")
                    continue

            results = benchmark.run(
                evaluator,
                model_id,
                source,
                limit=config.PRELIM_LIMIT_PER_CATEGORY,
                previous_results=resume_res,
                api_model_id=api_model_id,
            )

            if results:
                db.save_result(model_id, category, results)
                if any(item.get("invalid_model") for item in results):
                    print(f"   {model_id} bu endpoint icin gecersiz; diger kategoriler atlaniyor.")
                    break
                if has_blocking_provider_error(results):
                    print(f"   {model_id} hesap/yetki/kredi hatasina takildi; diger kategoriler atlaniyor.")
                    break
                if any(item.get("rate_limited") for item in results):
                    print(f"   {model_id} rate limit'e takildi; diger kategoriler atlaniyor.")
                    break
            else:
                print(f"   {category} kategorisi basarisiz oldu.")

    print("\n" + "=" * 60)
    print("ON TESTLER TAMAMLANDI")
    print("=" * 60)

    print("\nFinalist karsilastirmasi icin: python finalist_validation.py")
    print("\nAnaliz icin: python analyze_results.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
