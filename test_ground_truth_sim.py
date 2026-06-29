import json
import os
from agents.evaluator import Evaluator

def main():
    evaluator = Evaluator()

    # We will define a temporary ground truth dictionary for testing
    # and compare it against the best saved model prediction from our databases.
    
    with open("champion_results.json", "r", encoding="utf-8") as f:
        champ_data = json.load(f)
    with open("model_results.json", "r", encoding="utf-8") as f:
        model_data = json.load(f)

    def get_prediction(category, file_name):
        best_run = None
        best_score = -1
        for data in [champ_data, model_data]:
            for model_id, cats in data.items():
                if category in cats:
                    for run in cats[category]:
                        if run.get("file_name") == file_name:
                            score = run.get("score")
                            if score is not None and score > best_score:
                                best_score = score
                                best_run = run
        return best_run.get("raw_output") if best_run else None

    # Let's inspect what files we are validating
    targets = {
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

    for cat, fns in targets.items():
        print(f"\n==================== {cat.upper()} ====================")
        for fn in fns:
            pred = get_prediction(cat, fn)
            if not pred:
                print(f"No prediction found for {fn}")
                continue
            
            # Load current ground truth from disk
            ans_path = os.path.join("data/answers", cat, os.path.splitext(fn)[0] + ".json")
            with open(ans_path, "r", encoding="utf-8") as f:
                gt = json.load(f)
            
            metrics = evaluator.calculate_metrics(pred, gt)
            print(f"File: {fn} | Current Score: {metrics['score']}% | CER: {metrics['cer']}% | WER: {metrics['wer']}%")

if __name__ == "__main__":
    main()
