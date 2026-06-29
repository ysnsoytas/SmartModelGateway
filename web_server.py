import os
import sys
import time
import json
import traceback
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Ensure the root path is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from core.database import Database
from core.api_client import APIClient
from agents.benchmarks import get_benchmark_prompt, get_fallback_prompt, get_benchmark_meta

# Set console encoding to UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

app = FastAPI(title="SmartModel Gateway API", version="1.0.0")

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(config.DATA_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


def build_efficiency_baseline(run_groups):
    total_tokens = []
    latencies = []
    for runs in run_groups:
        for item in runs:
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


def calculate_balanced_efficiency(score, total_tokens, latency_ms, baseline):
    if not baseline or not isinstance(score, (int, float)):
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

def source_for_model(model_id):
    """Detects provider source for a given model ID."""
    if "::" in model_id:
        return model_id.split("::", 1)[0]
    return "OpenRouter"

def api_model_for_model(model_id):
    """Detects clean api model id from a full route model ID."""
    if "::" in model_id:
        return model_id.split("::", 1)[1]
    return model_id

@app.get("/api/categories")
def get_categories():
    """Returns the benchmark categories with display names and prompt metadata."""
    categories_list = []
    for cat in config.CATEGORIES:
        meta = get_benchmark_meta(cat)
        categories_list.append({
            "id": cat,
            "display_name": meta.get("display_name", cat.capitalize().replace("_", " ")),
            "prompt_version": meta.get("prompt_version"),
            "prompt_hash": meta.get("prompt_hash")
        })
    return {"categories": categories_list}

@app.get("/api/rankings")
def get_rankings(category: str):
    """
    Returns sorted model rankings for a category.
    First tries to load finalist validation results from champion_results.json.
    Falls back to preliminary results from model_results.json if validation is empty.
    """
    if category not in config.CATEGORIES:
        raise HTTPException(status_code=400, detail="Invalid category")

    db = Database()
    
    # 1. Try loading finalist validation results (champions)
    champion_data = db._load(db.champion_db_path)
    meta = get_benchmark_meta(category)
    allowed_models = {
        item["model"]
        for item in db.get_category_leaders(
            category,
            limit=getattr(config, "CATEGORY_FINALIST_COUNT", 0),
        )
    }
    allowed_models.update(
        extra_model["model"]
        for extra_model in getattr(config, "CHAMPION_EXTRA_MODELS", [])
        if extra_model.get("model")
    )

    validation_models = []
    for model_id, categories in champion_data.items():
        if allowed_models and model_id not in allowed_models:
            continue

        runs = categories.get(category, [])
        valid_runs = [
            item for item in runs
            if item.get("file_selection") == "validation"
            and isinstance(item.get("score"), (int, float))
        ]

        if not valid_runs:
            continue

        validation_models.append((model_id, valid_runs))

    baseline = build_efficiency_baseline(
        valid_runs for _, valid_runs in validation_models
    )

    leaders = []
    for model_id, valid_runs in validation_models:
        avg_score = sum(item.get("score") for item in valid_runs) / len(valid_runs)
        avg_latency = sum(item.get("latency_ms", 0) for item in valid_runs) / len(valid_runs)
        avg_input = sum(item.get("input_tokens", 0) for item in valid_runs) / len(valid_runs)
        avg_output = sum(item.get("output_tokens", 0) for item in valid_runs) / len(valid_runs)
        avg_total = sum(item.get("total_tokens", 0) for item in valid_runs) / len(valid_runs)
        balanced_values = [
            value for value in (
                calculate_balanced_efficiency(
                    item.get("score"),
                    item.get("total_tokens"),
                    item.get("latency_ms"),
                    baseline,
                )
                for item in valid_runs
            )
            if isinstance(value, (int, float))
        ]
        avg_balanced = (
            sum(balanced_values) / len(balanced_values)
            if balanced_values
            else None
        )
        
        first_run = valid_runs[0]
        leaders.append({
            "model": model_id,
            "api_model_id": first_run.get("api_model_id", api_model_for_model(model_id)),
            "source": first_run.get("source", source_for_model(model_id)),
            "score": round(avg_score, 2),
            "latency_ms": round(avg_latency),
            "input_tokens": round(avg_input),
            "output_tokens": round(avg_output),
            "total_tokens": round(avg_total),
            "balanced_efficiency": round(avg_balanced, 6) if avg_balanced is not None else None,
            "runs": len(valid_runs),
            "is_validation": True
        })

    # 2. Fall back to preliminary runs if no validation results exist
    if not leaders:
        prelim_leaders = db.get_category_leaders(category, limit=0)
        for item in prelim_leaders:
            model_id = item["model"]
            
            # Retrieve detailed runs to calculate token avgs
            prelim_res = db.get_model_category_results(model_id, category, is_champion=False)
            valid_prelim = [
                r for r in prelim_res 
                if isinstance(r.get("score"), (int, float)) and r.get("score") > 0
            ]
            
            avg_input = sum(r.get("input_tokens", 0) for r in valid_prelim) / len(valid_prelim) if valid_prelim else 0
            avg_output = sum(r.get("output_tokens", 0) for r in valid_prelim) / len(valid_prelim) if valid_prelim else 0
            avg_total = sum(r.get("total_tokens", 0) for r in valid_prelim) / len(valid_prelim) if valid_prelim else 0
            
            source = valid_prelim[0].get("source", source_for_model(model_id)) if valid_prelim else source_for_model(model_id)
            api_model_id = valid_prelim[0].get("api_model_id", api_model_for_model(model_id)) if valid_prelim else api_model_for_model(model_id)
            
            leaders.append({
                "model": model_id,
                "api_model_id": api_model_id,
                "source": source,
                "score": round(item["score"], 2),
                "latency_ms": round(item["latency_ms"]),
                "input_tokens": round(avg_input),
                "output_tokens": round(avg_output),
                "total_tokens": round(avg_total),
                "runs": item["runs"],
                "is_validation": False
            })

    # Sort: Score Descending, Latency Ascending, Model name Alphabetical
    leaders.sort(key=lambda x: (-x["score"], x["latency_ms"], x["model"].lower()))
    for idx, item in enumerate(leaders, 1):
        item["rank"] = idx

    return {"rankings": leaders}

@app.post("/api/ocr")
async def run_ocr(
    category: str = Form(...),
    model_id: str = Form(...),
    source: str = Form(...),
    api_model_id: str = Form(None),
    file: UploadFile = File(...)
):
    """Runs OCR on an uploaded file using a specified model and category prompt."""
    if category not in config.CATEGORIES:
        raise HTTPException(status_code=400, detail="Invalid category")

    # Save uploaded file
    file_ext = os.path.splitext(file.filename)[1]
    temp_filename = f"upload_{int(time.time())}{file_ext}"
    temp_path = os.path.join(UPLOAD_DIR, temp_filename)

    try:
        with open(temp_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    # Initialize client & fetch prompt configs
    client = APIClient()
    combined_prompt = get_benchmark_prompt(category)
    fallback_prompt = get_fallback_prompt(category) or "Extract all visible text from the image. Return plain text only."

    request_model_id = api_model_id or api_model_for_model(model_id)
    model_source = source or source_for_model(model_id)

    print(f"[API] Running OCR on {file.filename} using model={request_model_id} (source={model_source}) in category={category}")

    try:
        t_start = time.time()
        api_result = client.send_request(
            request_model_id,
            model_source,
            combined_prompt,
            temp_path,
            fallback_prompt=fallback_prompt
        )
        latency = api_result.get("latency_ms") or ((time.time() - t_start) * 1000)

        # Cleanup file
        if os.path.exists(temp_path):
            os.remove(temp_path)

        # Process output
        content_out = api_result.get("content")
        error_out = api_result.get("error")

        if error_out:
            print(f"[API] API client returned error: {error_out}")
            return {
                "success": False,
                "error": error_out,
                "latency_ms": round(latency),
                "error_type": api_result.get("error_type"),
                "rate_limited": api_result.get("rate_limited", False)
            }

        return {
            "success": True,
            "content": content_out,
            "latency_ms": round(latency),
            "total_tokens": api_result.get("total_tokens", 0),
            "input_tokens": api_result.get("input_tokens", 0),
            "output_tokens": api_result.get("output_tokens", 0),
            "efficiency_per_1k_input_tokens": round(100 * 1000 / api_result.get("input_tokens"), 2) if api_result.get("input_tokens") else None
        }

    except Exception as e:
        # Ensure cleanup on failure
        if os.path.exists(temp_path):
            os.remove(temp_path)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"OCR execution failed: {str(e)}")

# Mount static build folder of Vite frontend if it exists (for production build)
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "dist")
if os.path.isdir(static_dir):
    app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")
    print(f"[API] Production frontend static assets served from: {static_dir}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_server:app", host="127.0.0.1", port=8000, reload=True)
