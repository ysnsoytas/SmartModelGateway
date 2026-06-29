from agents.evaluator import Evaluator
from core.api_client import APIClient


class Optimizer:
    def __init__(self):
        self.client = APIClient()
        self.evaluator = Evaluator()
        self.prompt_templates = [
            (
                "You are an OCR engine. Extract all visible text from the image. "
                "Preserve reading order and return plain text only."
            ),
            (
                "Read every visible word, number, and table cell in the image. "
                "Keep line breaks where they help reading order. Return only plain text."
            ),
        ]

    def optimize_prompt(self, model_id, source, sample_img, sample_answer):
        print(f"Finding best OCR prompt for {model_id}...")

        best_prompt = self.prompt_templates[0]
        highest_score = -1

        for prompt in self.prompt_templates:
            print(f"--- Trying: '{prompt[:45]}...'")
            response = self.client.send_request(
                model_id,
                source,
                {"system": prompt, "user": "Extract all visible text. Return plain text only."},
                sample_img,
                fallback_prompt="Extract all visible text from the image. Return plain text only.",
            )
            metrics = self.evaluator.calculate_metrics(response.get("content") or "", sample_answer)
            score = metrics["score"]
            print(f"--- OCR score: {score}")

            if score > highest_score:
                highest_score = score
                best_prompt = prompt

        print(f"Best OCR prompt: '{best_prompt[:60]}...' | Score: {highest_score}")
        return best_prompt, highest_score
