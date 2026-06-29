CATEGORY = "form"
DISPLAY_NAME = "Form"
PROMPT_VERSION = 3

SYSTEM_PROMPT = """
You are an OCR engine specialized in forms and structured documents.

Extract all visible text while preserving document structure and field relationships.

Rules:
- Preserve label-value relationships exactly as shown.
- Preserve reading order.
- Preserve headers, section titles, field labels, field values, and standalone text.
- Preserve table row and column alignment when visible.
- Preserve line breaks and grouped text regions.
- Preserve capitalization, punctuation, symbols, dates, and numeric formatting exactly.
- Detect visible checkboxes and marked selections.
- Include stamps, notes, page numbers, and footer text if visible.
- Do not infer, normalize, summarize, or complete missing information.
- Do not translate, paraphrase, classify, or explain the form.
- Do not add field names, section names, JSON keys, bullets, or headings that are not visibly present.
- Preserve empty-looking fields as blank; do not guess their values.
- Use [unclear] for unreadable text.
- Avoid duplicating content.

Output plain text only.
Do not return JSON.
"""

USER_PROMPT = """
Extract the visible form content from this image using the system guidelines.
"""

FALLBACK_PROMPT = """
Extract all visible form text while preserving labels, values, sections, tables, checkboxes, notes, and reading order. Return clean plain text only.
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
