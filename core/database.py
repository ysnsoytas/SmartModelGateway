import json
import os

import config
from agents.benchmarks import get_benchmark_meta


class Database:
    def __init__(self):
        self.db_path = config.DATABASE_FILE
        self.champion_db_path = config.CHAMPION_DATABASE_FILE

    def _load(self, path):
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, path, data):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    def _current_category_results(self, category, files):
        meta = get_benchmark_meta(category)
        return [
            item for item in files
            if item.get("benchmark_mode") == config.BENCHMARK_MODE
            and item.get("prompt_category") == category
            and item.get("prompt_version") == meta["prompt_version"]
            and item.get("prompt_hash") == meta["prompt_hash"]
        ]

    def get_all_models(self):
        data = self._load(self.db_path)
        return list(data.keys())

    def get_model_category_results(self, model_id, category, is_champion=False):
        db_path = self.champion_db_path if is_champion else self.db_path
        data = self._load(db_path)
        return data.get(model_id, {}).get(category, [])

    def save_result(self, model_id, category, score_data):
        data = self._load(self.db_path)
        data.setdefault(model_id, {})
        data[model_id][category] = score_data
        self._save(self.db_path, data)

    def save_champion_result(self, model_id, category, score_data):
        data = self._load(self.champion_db_path)
        data.setdefault(model_id, {})
        data[model_id][category] = score_data
        self._save(self.champion_db_path, data)

    def get_leader(self, category):
        leaders = self.get_category_leaders(category, limit=1)
        return leaders[0] if leaders else None

    def get_category_leaders(self, category, limit=3):
        data = self._load(self.db_path)
        leaders = []

        for model_id, categories in data.items():
            files = self._current_category_results(category, categories.get(category, []))
            valid_files = [
                item for item in files
                if isinstance(item.get("score"), (int, float)) and item.get("score") > 0
            ]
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
        return leaders[:limit] if limit else leaders

    def is_champion_tested(self, model_id):
        data = self._load(self.champion_db_path)
        categories = data.get(model_id, {})

        for category in config.CATEGORIES:
            files = self._current_category_results(category, categories.get(category, []))
            if files:
                return True
        return False
