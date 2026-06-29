import json
import sys

# Ensure UTF-8 output encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def get_best_run(data, category, file_name):
    best_run = None
    best_score = -1
    for model_id, cats in data.items():
        if category in cats:
            for run in cats[category]:
                if run.get("file_name") == file_name:
                    score = run.get("score")
                    if score is not None and score > best_score:
                        best_score = score
                        best_run = run
    return best_run

def main():
    files = {
        "invoice": [
            "X00016469612.jpg",
            "X00016469622.jpg",
            "X51005230616.jpg",
            "X51005268408.jpg"
        ],
        "form": [
            "0000971160.png",
            "00836816.png",
            "00920294.png",
            "00922237.png"
        ]
    }

    # Load databases
    with open("model_results.json", "r", encoding="utf-8") as f:
        model_data = json.load(f)
    with open("champion_results.json", "r", encoding="utf-8") as f:
        champ_data = json.load(f)

    for category, file_names in files.items():
        print(f"\n==================== {category.upper()} ====================")
        for fn in file_names:
            print(f"\n--- {fn} ---")
            run = get_best_run(champ_data, category, fn)
            if not run:
                run = get_best_run(model_data, category, fn)
            if run:
                print(f"Best Model: {run.get('model_route_id')} | Score: {run.get('score')}%")
                print("Raw Output:")
                raw_out = run.get("raw_output")
                # print safely
                print(raw_out.encode('utf-8', errors='replace').decode('utf-8'))
            else:
                print("No runs found.")

if __name__ == "__main__":
    main()
