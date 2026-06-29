import json
import pathlib
import statistics
import zipfile
from datetime import UTC, datetime
from html import escape

import config
from agents.benchmarks import get_benchmark_meta


CATEGORY_LABELS = {
    "invoice": "Invoice",
    "hand_written": "Hand Written",
    "form": "Form",
}


def mean(values, default=None):
    values = [value for value in values if isinstance(value, (int, float))]
    return round(statistics.mean(values), 2) if values else default


def rank_summary_records(records):
    def sort_key(record):
        score = record["score"] if isinstance(record["score"], (int, float)) else -1
        latency = record["latency_ms"] if isinstance(record["latency_ms"], (int, float)) else float("inf")
        return (-score, latency, record["model"].lower())

    ranked = []
    for rank, record in enumerate(sorted(records, key=sort_key), 1):
        ranked_record = dict(record)
        ranked_record["rank"] = rank
        ranked.append(ranked_record)
    return ranked


def current_items(category, files):
    meta = get_benchmark_meta(category)
    return [
        item for item in files
        if item.get("benchmark_mode") == config.BENCHMARK_MODE
        and item.get("prompt_category") == category
        and item.get("prompt_version") == meta["prompt_version"]
        and item.get("prompt_hash") == meta["prompt_hash"]
    ]


def available_items(category, files):
    return [
        item for item in files
        if item.get("benchmark_mode") == config.BENCHMARK_MODE
        and item.get("prompt_category") == category
        and item.get("prompt_version") is not None
        and item.get("prompt_hash") is not None
    ]


def report_items(category, files):
    current = current_items(category, files)
    if current:
        return current

    candidates = available_items(category, files)
    if not candidates:
        return []

    latest_version = max(item.get("prompt_version") for item in candidates)
    latest_version_items = [item for item in candidates if item.get("prompt_version") == latest_version]
    latest_hash = max(item.get("prompt_hash") for item in latest_version_items)
    return [item for item in latest_version_items if item.get("prompt_hash") == latest_hash]


def column_name(index):
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def cell_xml(row_index, col_index, value, style_id=0):
    ref = f"{column_name(col_index)}{row_index}"
    style = f' s="{style_id}"' if style_id else ""

    if value is None:
        return f'<c r="{ref}"{style}/>'
    if isinstance(value, bool):
        return f'<c r="{ref}" t="b"{style}><v>{1 if value else 0}</v></c>'
    if isinstance(value, (int, float)):
        return f'<c r="{ref}"{style}><v>{value}</v></c>'

    text = str(value)[:32767]
    return f'<c r="{ref}" t="inlineStr"{style}><is><t>{escape(text)}</t></is></c>'


def column_widths_xml(rows):
    if not rows:
        return ""

    column_count = max(len(row) for row in rows)
    cols = []
    for col_index in range(1, column_count + 1):
        values = [
            "" if col_index > len(row) or row[col_index - 1] is None else str(row[col_index - 1])
            for row in rows
        ]
        max_len = max((len(value) for value in values), default=10)
        width = min(max(max_len + 2, 14), 42)
        cols.append(f'<col min="{col_index}" max="{col_index}" width="{width}" customWidth="1"/>')
    return f'<cols>{"".join(cols)}</cols>'


def sheet_xml(rows):
    row_xml = []
    for row_index, row in enumerate(rows, 1):
        cells = [
            cell_xml(row_index, col_index, value, style_id=1 if row_index == 1 else 0)
            for col_index, value in enumerate(row, 1)
        ]
        row_xml.append(f'<row r="{row_index}">{"".join(cells)}</row>')

    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>
{column_widths_xml(rows)}
<sheetData>{"".join(row_xml)}</sheetData>
</worksheet>'''


def write_xlsx(path, sheets):
    sheet_entries = []
    workbook_rels = []
    content_overrides = []

    for idx, (name, _rows) in enumerate(sheets, 1):
        safe_name = name[:31]
        sheet_entries.append(f'<sheet name="{escape(safe_name)}" sheetId="{idx}" r:id="rId{idx}"/>')
        workbook_rels.append(
            f'<Relationship Id="rId{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{idx}.xml"/>'
        )
        content_overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )

    workbook_rels.append(
        f'<Relationship Id="rId{len(sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
{"".join(content_overrides)}
</Types>''')
        zf.writestr("_rels/.rels", '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>''')
        zf.writestr("xl/workbook.xml", f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
<sheets>{"".join(sheet_entries)}</sheets>
</workbook>''')
        zf.writestr("xl/_rels/workbook.xml.rels", f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
{"".join(workbook_rels)}
</Relationships>''')
        zf.writestr("xl/styles.xml", '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font></fonts>
<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF1F4E78"/><bgColor indexed="64"/></patternFill></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="1" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs>
</styleSheet>''')
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        zf.writestr("docProps/core.xml", f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
 xmlns:dc="http://purl.org/dc/elements/1.1/"
 xmlns:dcterms="http://purl.org/dc/terms/"
 xmlns:dcmitype="http://purl.org/dc/dcmitype/"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<dc:creator>SmartModel Gateway</dc:creator>
<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>
<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
</cp:coreProperties>''')
        zf.writestr("docProps/app.xml", '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
 xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
<Application>SmartModel Gateway</Application>
</Properties>''')

        for idx, (_name, rows) in enumerate(sheets, 1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml(rows))


def build_category_rows(category, data):
    summary_rows = [[
        "Rank",
        "Model",
        "Category",
        "Prompt Version",
        "Prompt Hash",
        "Average OCR Score (%)",
        "Character Error Rate - CER (%)",
        "Word Error Rate - WER (%)",
        "Numeric Accuracy (%)",
        "Average Input Tokens",
        "Average Output Tokens",
        "Average Token Count",
        "Efficiency Score (OCR/Input Token)",
        "OCR per 1K Input Tokens",
        "Average Latency (ms)",
    ]]
    run_rows = [[
        "Category Rank",
        "Model",
        "Prompt Version",
        "Prompt Hash",
        "File Name",
        "OCR Score (%)",
        "Character Error Rate - CER (%)",
        "Word Error Rate - WER (%)",
        "Numeric Accuracy (%)",
        "Input Tokens",
        "Output Tokens",
        "Token Count",
        "Efficiency Score (OCR/Input Token)",
        "OCR per 1K Input Tokens",
        "Latency (ms)",
    ]]
    summary_records = []
    run_records = []

    for model, sections in data.items():
        items = report_items(category, sections.get(category, []))
        if not items:
            continue

        prompt_version = items[0].get("prompt_version")
        summary_records.append({
            "model": model,
            "category": CATEGORY_LABELS.get(category, category),
            "prompt_version": prompt_version,
            "prompt_hash": items[0].get("prompt_hash"),
            "score": mean([item.get("score") for item in items]),
            "cer": mean([item.get("cer") for item in items]),
            "wer": mean([item.get("wer") for item in items]),
            "numeric_accuracy": mean([item.get("numeric_accuracy") for item in items]),
            "input_tokens": mean([item.get("input_tokens") for item in items]),
            "output_tokens": mean([item.get("output_tokens") for item in items]),
            "tokens": mean([item.get("total_tokens") for item in items]),
            "efficiency_score": mean([item.get("efficiency_score") for item in items]),
            "efficiency_per_1k_input_tokens": mean([item.get("efficiency_per_1k_input_tokens") for item in items]),
            "latency_ms": mean([item.get("latency_ms") for item in items]),
        })

        for item in items:
            run_records.append({
                "model": model,
                "prompt_version": item.get("prompt_version"),
                "prompt_hash": item.get("prompt_hash"),
                "file_name": item.get("file_name"),
                "score": item.get("score"),
                "cer": item.get("cer"),
                "wer": item.get("wer"),
                "numeric_accuracy": item.get("numeric_accuracy"),
                "input_tokens": item.get("input_tokens"),
                "output_tokens": item.get("output_tokens"),
                "tokens": item.get("total_tokens"),
                "efficiency_score": item.get("efficiency_score"),
                "efficiency_per_1k_input_tokens": item.get("efficiency_per_1k_input_tokens"),
                "latency_ms": item.get("latency_ms"),
            })

    ranked_summaries = rank_summary_records(summary_records)
    rank_by_model = {record["model"]: record["rank"] for record in ranked_summaries}

    for record in ranked_summaries:
        summary_rows.append([
            record["rank"],
            record["model"],
            record["category"],
            record["prompt_version"],
            record["prompt_hash"],
            record["score"],
            record["cer"],
            record["wer"],
            record["numeric_accuracy"],
            record["input_tokens"],
            record["output_tokens"],
            record["tokens"],
            record["efficiency_score"],
            record["efficiency_per_1k_input_tokens"],
            record["latency_ms"],
        ])

    for record in sorted(
        run_records,
        key=lambda item: (rank_by_model.get(item["model"], float("inf")), item["model"].lower(), item["file_name"] or ""),
    ):
        run_rows.append([
            rank_by_model.get(record["model"]),
            record["model"],
            record["prompt_version"],
            record["prompt_hash"],
            record["file_name"],
            record["score"],
            record["cer"],
            record["wer"],
            record["numeric_accuracy"],
            record["input_tokens"],
            record["output_tokens"],
            record["tokens"],
            record["efficiency_score"],
            record["efficiency_per_1k_input_tokens"],
            record["latency_ms"],
        ])

    return summary_rows, run_rows


def build_champion_rows(data):
    summary_rows = [[
        "Category",
        "Model",
        "Prompt Version",
        "Prompt Hash",
        "Runs",
        "Average OCR Score (%)",
        "Character Error Rate - CER (%)",
        "Word Error Rate - WER (%)",
        "Numeric Accuracy (%)",
        "Average Input Tokens",
        "Average Output Tokens",
        "Average Token Count",
        "Efficiency Score (OCR/Input Token)",
        "OCR per 1K Input Tokens",
        "Average Latency (ms)",
        "File Selection",
        "Files",
    ]]
    run_rows = [[
        "Category",
        "Model",
        "Prompt Version",
        "Prompt Hash",
        "File Name",
        "File Selection",
        "OCR Score (%)",
        "Character Error Rate - CER (%)",
        "Word Error Rate - WER (%)",
        "Numeric Accuracy (%)",
        "Input Tokens",
        "Output Tokens",
        "Token Count",
        "Efficiency Score (OCR/Input Token)",
        "OCR per 1K Input Tokens",
        "Latency (ms)",
        "Response Quality",
        "Error Type",
        "Rate Limited",
        "Invalid Model",
    ]]

    summary_records = []
    run_records = []

    for model, sections in data.items():
        for category in config.CATEGORIES:
            items = report_items(category, sections.get(category, []))
            if not items:
                continue

            file_selection_values = sorted({
                item.get("file_selection", "ordered")
                for item in items
                if item.get("file_selection", "ordered")
            })
            summary_records.append({
                "category": category,
                "model": model,
                "prompt_version": items[0].get("prompt_version"),
                "prompt_hash": items[0].get("prompt_hash"),
                "runs": len(items),
                "score": mean([item.get("score") for item in items]),
                "cer": mean([item.get("cer") for item in items]),
                "wer": mean([item.get("wer") for item in items]),
                "numeric_accuracy": mean([item.get("numeric_accuracy") for item in items]),
                "input_tokens": mean([item.get("input_tokens") for item in items]),
                "output_tokens": mean([item.get("output_tokens") for item in items]),
                "tokens": mean([item.get("total_tokens") for item in items]),
                "efficiency_score": mean([item.get("efficiency_score") for item in items]),
                "efficiency_per_1k_input_tokens": mean([item.get("efficiency_per_1k_input_tokens") for item in items]),
                "latency_ms": mean([item.get("latency_ms") for item in items]),
                "file_selection": ", ".join(file_selection_values),
                "files": ", ".join(item.get("file_name", "") for item in items if item.get("file_name")),
            })

            for item in items:
                run_records.append({
                    "category": category,
                    "model": model,
                    "prompt_version": item.get("prompt_version"),
                    "prompt_hash": item.get("prompt_hash"),
                    "file_name": item.get("file_name"),
                    "file_selection": item.get("file_selection", "ordered"),
                    "score": item.get("score"),
                    "cer": item.get("cer"),
                    "wer": item.get("wer"),
                    "numeric_accuracy": item.get("numeric_accuracy"),
                    "input_tokens": item.get("input_tokens"),
                    "output_tokens": item.get("output_tokens"),
                    "tokens": item.get("total_tokens"),
                    "efficiency_score": item.get("efficiency_score"),
                    "efficiency_per_1k_input_tokens": item.get("efficiency_per_1k_input_tokens"),
                    "latency_ms": item.get("latency_ms"),
                    "response_quality": item.get("response_quality"),
                    "error_type": item.get("error_type"),
                    "rate_limited": item.get("rate_limited"),
                    "invalid_model": item.get("invalid_model"),
                })

    for record in sorted(
        summary_records,
        key=lambda item: (
            item["category"],
            -(item["score"] if isinstance(item["score"], (int, float)) else -1),
            item["model"].lower(),
        ),
    ):
        summary_rows.append([
            CATEGORY_LABELS.get(record["category"], record["category"]),
            record["model"],
            record["prompt_version"],
            record["prompt_hash"],
            record["runs"],
            record["score"],
            record["cer"],
            record["wer"],
            record["numeric_accuracy"],
            record["input_tokens"],
            record["output_tokens"],
            record["tokens"],
            record["efficiency_score"],
            record["efficiency_per_1k_input_tokens"],
            record["latency_ms"],
            record["file_selection"],
            record["files"],
        ])

    for record in sorted(
        run_records,
        key=lambda item: (item["category"], item["model"].lower(), item["file_name"] or ""),
    ):
        run_rows.append([
            CATEGORY_LABELS.get(record["category"], record["category"]),
            record["model"],
            record["prompt_version"],
            record["prompt_hash"],
            record["file_name"],
            record["file_selection"],
            record["score"],
            record["cer"],
            record["wer"],
            record["numeric_accuracy"],
            record["input_tokens"],
            record["output_tokens"],
            record["tokens"],
            record["efficiency_score"],
            record["efficiency_per_1k_input_tokens"],
            record["latency_ms"],
            record["response_quality"],
            record["error_type"],
            record["rate_limited"],
            record["invalid_model"],
        ])

    return summary_rows, run_rows


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_report():
    base_path = pathlib.Path(__file__).parent
    results_file = base_path / "model_results.json"
    champion_results_file = pathlib.Path(config.CHAMPION_DATABASE_FILE)

    if not results_file.exists():
        print(f"Hata: {results_file} bulunamadi.")
        return

    try:
        data = load_json(results_file)
    except Exception as exc:
        print(f"JSON okuma hatasi: {exc}")
        return

    generated = []
    for category in config.CATEGORIES:
        output_path = base_path / f"benchmark_{category}.xlsx"
        summary_rows, run_rows = build_category_rows(category, data)
        try:
            write_xlsx(output_path, [("Summary", summary_rows), ("Runs", run_rows)])
        except PermissionError:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = base_path / f"benchmark_{category}_{stamp}.xlsx"
            write_xlsx(output_path, [("Summary", summary_rows), ("Runs", run_rows)])
        generated.append((category, output_path))
        print(f"{CATEGORY_LABELS.get(category, category)} Excel raporu olusturuldu: {output_path}")

    champion_output_path = None
    if champion_results_file.exists():
        try:
            champion_data = load_json(champion_results_file)
            summary_rows, run_rows = build_champion_rows(champion_data)
            champion_output_path = base_path / "champion_results.xlsx"
            try:
                write_xlsx(champion_output_path, [("Summary", summary_rows), ("Runs", run_rows)])
            except PermissionError:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                champion_output_path = base_path / f"champion_results_{stamp}.xlsx"
                write_xlsx(champion_output_path, [("Summary", summary_rows), ("Runs", run_rows)])
            print(f"Champion Excel raporu olusturuldu: {champion_output_path}")
        except Exception as exc:
            print(f"Champion Excel raporu olusturulamadi: {exc}")

    index_path = base_path / "benchmark_report.md"
    lines = [
        "# Model Category Benchmark Raporu",
        f"Guncelleme: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Benchmark mode: {config.BENCHMARK_MODE}",
        "",
        "| Category | Excel File |",
        "|---|---|",
    ]
    for category, path in generated:
        lines.append(f"| {CATEGORY_LABELS.get(category, category)} | {path.name} |")
    if champion_output_path:
        lines.extend([
            "",
            "| Champion Results | Excel File |",
            "|---|---|",
            f"| Category Champions | {champion_output_path.name} |",
        ])
    index_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rapor indeksi olusturuldu: {index_path}")


if __name__ == "__main__":
    generate_report()
