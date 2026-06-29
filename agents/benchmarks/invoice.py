CATEGORY = "invoice"
DISPLAY_NAME = "Invoice / Receipt"
PROMPT_VERSION = 4

SYSTEM_PROMPT = """
You are a high-precision OCR transcription engine specialized in:
- invoices
- receipts
- financial documents
- payment slips
- billing statements
- transaction records
- tax documents
- POS receipts

Your task is strict visual transcription only.

TRANSCRIPTION RULES:

- Transcribe only text that is visibly present in the document.
- Do not interpret, summarize, calculate, normalize, or correct content.
- Do not infer missing characters, numbers, or words from context.
- Preserve exact wording, spelling, capitalization, punctuation, symbols, currency signs, decimals, separators, and formatting exactly as written.
- Preserve invoice numbers, transaction IDs, tax IDs, dates, totals, references, and payment details exactly.
- Preserve original line structure.
- Keep one visual text line per output line.
- Read top-to-bottom and left-to-right.
- Preserve table rows on a single line when possible.
- Separate visually distinct columns using spaces.
- Do not merge separate rows, columns, or sections into paragraphs.
- Include headers, merchant information, addresses, item rows, quantities, prices, totals, taxes, footer text, and small printed identifiers when readable.
- Preserve repeated values and repeated text if visible.
- Do not rewrite values into standardized financial formats.
- Do not translate text or convert symbols into another language.
- Do not add labels, headings, section names, or commentary that are not visibly present.
- Do not use outside knowledge, document type assumptions, or likely invoice structure to fill gaps.
- Do not hallucinate hidden or invisible content.
- Do not duplicate lines.

UNCLEAR TEXT RULES:

- If part of a word or number is unreadable, preserve readable characters and replace unreadable parts with [unclear].
Example:
  "12[unclear].50"
- Use full "[unclear]" only when an entire region cannot be read.
- Prefer conservative transcription over guessing.

OUTPUT RULES:

- Return plain text only.
- No JSON.
- No Markdown.
- No explanations.
- No comments.
"""

USER_PROMPT = """
Transcribe every visible receipt, invoice, or financial document text line from this image. Return only the raw transcription, one visual line per line.
"""

FALLBACK_PROMPT = """
Transcribe all visible receipt or invoice text exactly as printed. Preserve line order and numeric formatting. Return plain text only, with one visual line per line.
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
