"""Build the technical report PDF from Markdown."""

from pathlib import Path

import markdown
from weasyprint import HTML, CSS

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"

SOURCE = REPORT / "technical_report.md"
STYLESHEET = REPORT / "report_style.css"
OUTPUT = REPORT / "technical_report.pdf"

source = SOURCE.read_text(encoding="utf-8")

body = markdown.markdown(
    source,
    extensions=[
        "tables",
        "fenced_code",
        "sane_lists",
    ],
    output_format="html5",
)

document = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <title>Running Qwen4-35B-A3B on a Single 24 GB GPU</title>
    <meta name="author" content="Tuncay Çelikkanat">
    <meta name="description" content="Independent empirical inference study">
    <meta name="keywords" content="Qwen4, NVIDIA L4, Quantization, EvalPlus">
</head>
<body>
{body}
</body>
</html>
"""

HTML(
    string=document,
    base_url=str(REPORT) + "/",
).write_pdf(
    str(OUTPUT),
    stylesheets=[CSS(filename=str(STYLESHEET))],
)

print(f"Generated: {OUTPUT}")
print(f"PDF size: {OUTPUT.stat().st_size / 1024:.2f} KiB")
