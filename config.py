import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

DATA_DIR = os.path.join(BASE_DIR, "data")
GOLDEN_DATASETS_DIR = os.path.join(DATA_DIR, "golden_datasets")
VALIDATION_SET_DIR = os.path.join(DATA_DIR, "validation_set")
ANSWERS_DIR = os.path.join(DATA_DIR, "answers")

# Each category has its own benchmark module under agents/benchmarks/.
CATEGORIES = ["invoice", "hand_written", "form"]
BENCHMARK_MODE = "category_prompt_benchmark"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

REQUEST_DELAY_SECONDS = 2
MAX_429_RETRIES = 4
MAX_TRANSIENT_NETWORK_RETRIES = 1
RETRY_BACKOFF_FACTOR = 1
INITIAL_RETRY_DELAY = 20
MAX_WAIT_SECONDS = 20
OPENROUTER_UPSTREAM_RATE_LIMIT_FAST_FAIL = True
GENERATION_TEMPERATURE = 0

OPENROUTER_FREE_MODEL_LIMIT = 20
GOOGLE_MODEL_LIMIT = 5

FALLBACK_TO_PAID_ON_OPENROUTER_FREE_RATE_LIMIT = False

SCOUT_REQUIRE_VISION = True
SCOUT_REQUIRE_OPEN_WEIGHT = False
SCOUT_REQUIRE_FREE_MODELS = False
# Caps the discovered catalog per provider when fetching candidates. 0 means no discovery cap.
SCOUT_MAX_MODELS_PER_PROVIDER = 0
SCOUT_SOURCE_MODEL_LIMITS = {
    "HuggingFace Router": 20,
}

# Caps the actual benchmark queue per provider. This keeps broad scouting from burning API limits.
BENCHMARK_MAX_MODELS_PER_PROVIDER = 10
BENCHMARK_MAX_TOTAL_MODELS = 50
BENCHMARK_INCLUDE_ALL_FREE_ROUTES = True

PRELIM_LIMIT_PER_CATEGORY = 1
CATEGORY_FINALIST_COUNT = 10
CATEGORY_VALIDATION_LIMIT = 3
CATEGORY_CHAMPION_LIMIT_PER_CATEGORY = CATEGORY_VALIDATION_LIMIT
CHAMPION_EXCLUDED_SOURCES = []
CHAMPION_SKIP_PAID_OPENROUTER = False
CHAMPION_OPENROUTER_FREE_FINALIST_COUNT = 0
CHAMPION_EXTRA_MODELS = [
    {
        "model": "Roboflow GLM-OCR::glm-ocr",
        "api_model_id": "glm-ocr",
        "source": "Roboflow GLM-OCR",
        "display_name": "Roboflow GLM",
        "allow_paid_openrouter": False,
    },
]

DATABASE_FILE = os.path.join(BASE_DIR, "model_results.json")
CHAMPION_DATABASE_FILE = os.path.join(BASE_DIR, "champion_results.json")
