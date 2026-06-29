import json
import os
import sys
from agents.evaluator import Evaluator

# Ensure UTF-8 output encoding
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def main():
    print("=" * 70, flush=True)
    print("HANDWRITTEN OCR DIAGNOSTIC TEST (DIRECT)", flush=True)
    print("=" * 70, flush=True)

    # Paths
    image_path = os.path.abspath("data/golden_datasets/hand_written/a01-003x.png")
    answer_path = os.path.abspath("data/answers/hand_written/a01-003x.json")

    print(f"Image Path: {image_path}", flush=True)
    print(f"Answer Path: {answer_path}", flush=True)

    if not os.path.exists(image_path):
        print("Error: Image file not found!", flush=True)
        return
    if not os.path.exists(answer_path):
        print("Error: Answer JSON file not found!", flush=True)
        return

    # Load Ground Truth
    print("Loading Ground Truth JSON...", flush=True)
    with open(answer_path, "r", encoding="utf-8") as f:
        ground_truth_json = json.load(f)

    # Initialize evaluator
    print("Initializing Evaluator...", flush=True)
    evaluator = Evaluator()

    print("Flattening Ground Truth...", flush=True)
    gt_text_flat = evaluator.flatten_ground_truth(ground_truth_json)
    gt_normalized = evaluator.normalize_text(gt_text_flat)

    # Select model that succeeded in the logs
    model_id = "models/gemini-2.5-flash"
    source = "Google Direct"

    print(f"Calling model '{model_id}' via '{source}'...", flush=True)
    prompt = evaluator.get_category_prompt("hand_written")
    
    api_result = evaluator.client.send_request(
        model_id=model_id,
        source=source,
        prompt=prompt,
        image_path=image_path
    )

    if api_result.get("error"):
        print(f"\n[!] API Error: {api_result.get('error')}", flush=True)
        return

    prediction_raw = api_result.get("content")
    print("\n--- RAW MODEL PREDICTION ---", flush=True)
    print(prediction_raw, flush=True)

    # Calculate metrics
    print("\nCalculating metrics...", flush=True)
    metrics = evaluator.calculate_metrics(prediction_raw, ground_truth_json)

    print("\n" + "=" * 70, flush=True)
    print("METRICS RESULTS", flush=True)
    print("=" * 70, flush=True)
    print(f"Accuracy Score: {metrics['score']}%", flush=True)
    print(f"Character Error Rate (CER): {metrics['cer']}%", flush=True)
    print(f"Word Error Rate (WER): {metrics['wer']}%", flush=True)
    print(f"Numeric Accuracy: {metrics['numeric_accuracy']}%", flush=True)

    pred_canonical = metrics['canonical_prediction']
    gt_canonical = metrics['canonical_ground_truth']

    gt_words = gt_canonical.split()
    pred_words = pred_canonical.split()

    print(f"\nGround Truth Words Count (Normalized): {len(gt_words)}", flush=True)
    print(f"Prediction Words Count (Normalized): {len(pred_words)}", flush=True)

    print("\n--- DETAILED CANONICAL COMPARISON (First 80 words) ---", flush=True)
    print(f"{'Index':<5} | {'Ground Truth (Golden)':<25} | {'Model Prediction':<25} | {'Match?':<8}", flush=True)
    print("-" * 75, flush=True)
    
    max_len = max(len(gt_words), len(pred_words))
    for i in range(min(max_len, 80)):
        gt_w = gt_words[i] if i < len(gt_words) else "<none>"
        pred_w = pred_words[i] if i < len(pred_words) else "<none>"
        
        status = "MATCH" if gt_w == pred_w else "DIFF"
        print(f"{i:<5} | {gt_w:<25} | {pred_w:<25} | {status:<8}", flush=True)

    if max_len > 80:
        print("...", flush=True)
        print(f"(Truncated {max_len - 80} words)", flush=True)

if __name__ == "__main__":
    main()
