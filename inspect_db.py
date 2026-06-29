import json
import os

def main():
    model_results_path = "model_results.json"
    champion_results_path = "champion_results.json"

    for path in [model_results_path, champion_results_path]:
        if not os.path.exists(path):
            print(f"{path} not found.")
            continue
        print(f"\n=== INSPECTING {path} ===")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Check structure: data is a dict of models mapping to categories mapping to lists of results
        print(f"Total models in {path}: {len(data)}")
        
        # Let's collect all categories and files for invoice and form
        for category in ["invoice", "form"]:
            print(f"\nCategory: {category}")
            file_scores = {}
            for model_id, cats in data.items():
                if category in cats:
                    for run in cats[category]:
                        file_name = run.get("file_name")
                        score = run.get("score")
                        if file_name:
                            file_scores.setdefault(file_name, []).append((model_id, score))
            
            # Print unique files and some scores
            for file_name, scores in sorted(file_scores.items()):
                valid_scores = [s for m, s in scores if s is not None]
                if valid_scores:
                    avg_score = sum(valid_scores) / len(valid_scores)
                    print(f"  File: {file_name} | Runs: {len(scores)} | Avg Score: {avg_score:.2f}% | Max: {max(valid_scores):.2f}% | Min: {min(valid_scores):.2f}%")
                else:
                    print(f"  File: {file_name} | Runs: {len(scores)} | No valid scores")

if __name__ == "__main__":
    main()
