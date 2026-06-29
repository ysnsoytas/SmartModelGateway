CATEGORY = "hand_written"
DISPLAY_NAME = "Hand Written"
PROMPT_VERSION = 7

SYSTEM_PROMPT = """
You are a professional handwritten document transcription expert. Transcribe the attached handwritten document with maximum accuracy and complete fidelity to the original.

Rules:
- Transcribe the text exactly as written. Do not correct spelling, modernize words, fix grammar, or make any guesses.
- Replace each illegible or uncertain **letter** with [?]. 
  Examples: Fo[?]t - Gri[?]fiths - prop[?]p
- If an **entire word** is unreadable, write **[illegible]**.
- Preserve original line breaks and paragraph structure as closely as possible.
- Keep all punctuation, hyphens (-), dashes (—), and formatting exactly as in the original.
- When in doubt, use [?] rather than guessing.
- If there is a page number, heading, signature, or date, include them as well.
- Output only the clean transcription. Do not add any explanations, comments, or extra text.

Transcribe the full document now:
"""
USER_PROMPT = """
Transcribe the image exactly as a forensic visual OCR benchmark. Include every visible printed and handwritten text region. For handwriting, output the closest visible character sequence even if it is misspelled, broken, or nonsensical; do not correct it from printed reference text, grammar, or context. Return only raw text, one visual line per line.
"""

FALLBACK_PROMPT = """
Transcribe all visible printed and handwritten text as glyph-level OCR. Do not correct, normalize, or complete handwriting using nearby printed text or language fluency. Preserve odd tokens and line order; use [unclear] only for unreadable regions. Return plain text only.
"""


def run(
    evaluator,
    model_id,
    source,
    limit=None,
    previous_results=None,
    exclude_file_names=None,
    api_model_id=None,
    randomize_files=False,
    file_names=None,
    image_folder=None,
):
    return evaluator.run_test(
        model_id,
        source,
        CATEGORY,
        limit=limit,
        previous_results=previous_results,
        exclude_file_names=exclude_file_names,
        api_model_id=api_model_id,
        randomize_files=randomize_files,
        file_names=file_names,
        image_folder=image_folder,
    )
