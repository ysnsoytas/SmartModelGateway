import json
from agents.evaluator import Evaluator

def main():
    evaluator = Evaluator()
    
    files_to_inspect = {
        "invoice": [
            ("data/answers/invoice/X00016469612.json", "X00016469612.jpg"),
            ("data/answers/invoice/X00016469622.json", "X00016469622.jpg"),
            ("data/answers/invoice/X51005230616.json", "X51005230616.jpg"),
            ("data/answers/invoice/X51005268408.json", "X51005268408.jpg"),
        ],
        "form": [
            ("data/answers/form/0000971160.json", "0000971160.png"),
            ("data/answers/form/00836816.json", "00836816.png"),
            ("data/answers/form/00920294.json", "00920294.png"),
            ("data/answers/form/00922237.json", "00922237.png"),
        ]
    }

    # Load champion_results.json to find predictions and mismatch examples
    with open("champion_results.json", "r", encoding="utf-8") as f:
        champ_data = json.load(f)

    with open("model_results.json", "r", encoding="utf-8") as f:
        model_data = json.load(f)

    for category, items in files_to_inspect.items():
        print(f"\n==================== CATEGORY: {category.upper()} ====================")
        for json_path, img_name in items:
            print(f"\n--- File: {img_name} ({json_path}) ---")
            with open(json_path, "r", encoding="utf-8") as f:
                gt_json = json.load(f)
            
            gt_flat = evaluator.flatten_ground_truth(gt_json)
            gt_normalized = evaluator.normalize_text(gt_flat)
            print(f"Ground Truth lines count: {len(gt_flat.splitlines())}")
            print(f"Ground Truth normalized character count: {len(gt_normalized)}")
            print("Ground Truth Snippet (First 300 chars):")
            print(gt_normalized[:300] + "...")

            # Let's find a prediction for this file
            found = False
            # check champion first
            for model_id, cats in champ_data.items():
                if category in cats:
                    for run in cats[category]:
                        if run.get("file_name") == img_name:
                            print(f"Model: {model_id} | Score: {run.get('score')}% | CER: {run.get('cer')}% | WER: {run.get('wer')}%")
                            print("Prediction Snippet (First 300 chars):")
                            pred_flat = evaluator.prediction_to_text(run.get("raw_output"))
                            pred_normalized = evaluator.normalize_text(pred_flat)
                            print(pred_normalized[:300] + "...")
                            
                            # Print words diff
                            gt_words = gt_normalized.split()
                            pred_words = pred_normalized.split()
                            print(f"GT Word Count: {len(gt_words)}, Pred Word Count: {len(pred_words)}")
                            # print first 5 mismatched words or first 10 words
                            print("Word-by-word diff (first 15 words):")
                            for idx in range(min(15, max(len(gt_words), len(pred_words)))):
                                g = gt_words[idx] if idx < len(gt_words) else "<missing>"
                                p = pred_words[idx] if idx < len(pred_words) else "<missing>"
                                status = "MATCH" if g == p else "DIFF"
                                print(f"  {idx}: GT='{g}' | PRED='{p}' -> {status}")
                            
                            found = True
                            break
                if found:
                    break
            
            if not found:
                # check model_results.json
                for model_id, cats in model_data.items():
                    if category in cats:
                        for run in cats[category]:
                            if run.get("file_name") == img_name:
                                print(f"Model: {model_id} | Score: {run.get('score')}% | CER: {run.get('cer')}% | WER: {run.get('wer')}%")
                                print("Prediction Snippet (First 300 chars):")
                                pred_flat = evaluator.prediction_to_text(run.get("raw_output"))
                                pred_normalized = evaluator.normalize_text(pred_flat)
                                print(pred_normalized[:300] + "...")
                                
                                gt_words = gt_normalized.split()
                                pred_words = pred_normalized.split()
                                print(f"GT Word Count: {len(gt_words)}, Pred Word Count: {len(pred_words)}")
                                print("Word-by-word diff (first 15 words):")
                                for idx in range(min(15, max(len(gt_words), len(pred_words)))):
                                    g = gt_words[idx] if idx < len(gt_words) else "<missing>"
                                    p = pred_words[idx] if idx < len(pred_words) else "<missing>"
                                    status = "MATCH" if g == p else "DIFF"
                                    print(f"  {idx}: GT='{g}' | PRED='{p}' -> {status}")
                                found = True
                                break
                    if found:
                        break

if __name__ == "__main__":
    main()
