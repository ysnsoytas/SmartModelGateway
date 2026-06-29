import hashlib

from agents.benchmarks import form, hand_written, invoice


BENCHMARKS = {
    invoice.CATEGORY: invoice,
    hand_written.CATEGORY: hand_written,
    form.CATEGORY: form,
}


def get_benchmark(category):
    try:
        return BENCHMARKS[category]
    except KeyError as exc:
        available = ", ".join(sorted(BENCHMARKS))
        raise KeyError(f"Unknown benchmark category: {category}. Available: {available}") from exc


def get_benchmark_prompt(category):
    benchmark = get_benchmark(category)
    return {
        "system": benchmark.SYSTEM_PROMPT.strip(),
        "user": benchmark.USER_PROMPT.strip(),
    }


def get_fallback_prompt(category):
    benchmark = get_benchmark(category)
    return benchmark.FALLBACK_PROMPT.strip()


def get_prompt_hash(category):
    benchmark = get_benchmark(category)
    prompt_parts = [
        benchmark.SYSTEM_PROMPT.strip(),
        benchmark.USER_PROMPT.strip(),
        benchmark.FALLBACK_PROMPT.strip(),
    ]
    prompt_text = "\n---\n".join(prompt_parts)
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]


def get_benchmark_meta(category):
    benchmark = get_benchmark(category)
    return {
        "category": benchmark.CATEGORY,
        "display_name": benchmark.DISPLAY_NAME,
        "prompt_version": benchmark.PROMPT_VERSION,
        "prompt_hash": get_prompt_hash(category),
        "module": benchmark.__name__,
    }
