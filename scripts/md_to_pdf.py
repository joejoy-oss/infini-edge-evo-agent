#!/usr/bin/env python3
"""Zero-dependency Markdown -> styled HTML -> headless Chrome PDF renderer."""

import html
import re
import subprocess
import sys
from pathlib import Path


def render_inline(text: str) -> str:
    # Protect inline code first
    code_tokens = []

    def _stash_code(m):
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, text)
    text = html.escape(text)
    # Links [label](url)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        r'<a href="\2">\1</a>',
        text,
    )
    # Bold & italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)
    # Restore code
    for i, tok in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{i}\x00", tok)
    return text


def md_to_html_body(md: str) -> str:
    lines = md.splitlines()
    out = []
    i = 0
    n = len(lines)

    def flush_para(buf):
        if buf:
            out.append(f"<p>{render_inline(' '.join(buf))}</p>")
            buf.clear()

    para = []
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Standalone image line: ![alt](src)
        img_m = re.fullmatch(r"!\[([^\]]*)\]\(([^)\s]+)\)", stripped)
        if img_m:
            flush_para(para)
            alt = html.escape(img_m.group(1))
            out.append(f'<figure class="fig"><img src="{html.escape(img_m.group(2))}" alt="{alt}"></figure>')
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            flush_para(para)
            lang = stripped[3:].strip()
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            code_str = html.escape("\n".join(code_lines))
            out.append(f'<pre class="code-block"><code class="lang-{html.escape(lang)}">{code_str}</code></pre>')
            i += 1
            continue

        # Blank line
        if not stripped:
            flush_para(para)
            i += 1
            continue

        # Horizontal rule
        if re.match(r"^-{3,}$", stripped):
            flush_para(para)
            out.append("<hr/>")
            i += 1
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            flush_para(para)
            level = len(hm.group(1))
            out.append(f"<h{level}>{render_inline(hm.group(2))}</h{level}>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            flush_para(para)
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(render_inline(re.sub(r"^>\s?", "", lines[i].strip())))
                i += 1
            out.append(f"<blockquote><p>{'<br/>'.join(q_lines)}</p></blockquote>")
            continue

        # Table
        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:-]+\|[\s|:-]+$", lines[i + 1].strip()):
            flush_para(para)
            def split_row(r):
                r = r.strip()
                if r.startswith("|"):
                    r = r[1:]
                if r.endswith("|"):
                    r = r[:-1]
                return [c.strip() for c in r.split("|")]

            headers = split_row(stripped)
            i += 2
            rows = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                rows.append(split_row(lines[i]))
                i += 1
            thead = "".join(f"<th>{render_inline(h)}</th>" for h in headers)
            tbody = ""
            for r in rows:
                cells = "".join(f"<td>{render_inline(c)}</td>" for c in r)
                tbody += f"<tr>{cells}</tr>"
            out.append(f'<div class="table-wrap"><table><thead><tr>{thead}</tr></thead><tbody>{tbody}</tbody></table></div>')
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            flush_para(para)
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                item_text = re.sub(r"^\s*[-*]\s+", "", lines[i]).strip()
                items.append(f"<li>{render_inline(item_text)}</li>")
                i += 1
            out.append(f"<ul>{''.join(items)}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            flush_para(para)
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                item_text = re.sub(r"^\s*\d+\.\s+", "", lines[i]).strip()
                items.append(f"<li>{render_inline(item_text)}</li>")
                i += 1
            out.append(f"<ol>{''.join(items)}</ol>")
            continue

        para.append(stripped)
        i += 1

    flush_para(para)
    return "\n".join(out)


CSS = """
@page {
  size: A4;
  margin: 15mm 15mm 16mm 15mm;
  @bottom-right {
    content: counter(page) " / " counter(pages);
    font-family: "Noto Sans CJK SC", sans-serif;
    font-size: 8.5pt;
    color: #64748b;
  }
  @bottom-left {
    content: "__FOOTER_TEXT__";
    font-family: "Noto Sans CJK SC", sans-serif;
    font-size: 8pt;
    color: #94a3b8;
  }
}
* { box-sizing: border-box; }
body {
  font-family: "Noto Sans CJK SC", "Noto Serif CJK SC", sans-serif;
  font-size: 9.6pt;
  line-height: 1.58;
  color: #1e293b;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 18pt;
  line-height: 1.3;
  color: #0f172a;
  border-bottom: 2px solid #0f172a;
  padding-bottom: 6px;
  margin: 0 0 11px 0;
}
h2 {
  font-size: 13pt;
  color: #0f172a;
  border-left: 4px solid #2563eb;
  padding-left: 9px;
  margin: 16px 0 8px 0;
  page-break-after: avoid;
}
h3 {
  font-size: 10.8pt;
  color: #1e3a8a;
  margin: 12px 0 5px 0;
  page-break-after: avoid;
}
h4 {
  font-size: 10.2pt;
  color: #334155;
  margin: 10px 0 4px 0;
  page-break-after: avoid;
}
p {
  margin: 0 0 8px 0;
  text-align: justify;
}
ul, ol {
  margin: 4px 0 10px 0;
  padding-left: 20px;
}
li {
  margin: 3px 0;
}
blockquote {
  margin: 10px 0 12px 0;
  padding: 8px 12px;
  background: #f1f5f9;
  border-left: 3px solid #2563eb;
  color: #334155;
  font-size: 9.5pt;
}
blockquote p { margin: 0; }
code {
  font-family: "Noto Sans Mono CJK SC", monospace;
  font-size: 8.8pt;
  background: #f1f5f9;
  padding: 1px 4px;
  border-radius: 3px;
  color: #0f172a;
}
pre.code-block {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-radius: 5px;
  padding: 10px 12px;
  overflow-x: auto;
  font-size: 8.5pt;
  line-height: 1.45;
  page-break-inside: avoid;
}
pre.code-block code {
  background: transparent;
  padding: 0;
}
.table-wrap {
  margin: 10px 0 14px 0;
  page-break-inside: auto;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 8.5pt;
  line-height: 1.45;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th {
  background: #0f172a;
  color: #ffffff;
  font-weight: 600;
  text-align: left;
  padding: 6px 7px;
  border: 1px solid #0f172a;
}
td {
  padding: 5px 7px;
  border: 1px solid #cbd5e1;
  vertical-align: top;
}
tbody tr:nth-child(even) {
  background: #f8fafc;
}
a {
  color: #1d4ed8;
  text-decoration: none;
}
.fig { margin: 10px 0 14px; break-inside: avoid; page-break-inside: avoid; }
.fig img { width: 100%; display: block; border: 1px solid #e2e8f0; border-radius: 6px; }
hr {
  border: none;
  border-top: 1px solid #cbd5e1;
  margin: 16px 0;
}
"""


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: md_to_pdf.py <input.md> <output.pdf> [output.html]")
    md_path = Path(sys.argv[1]).resolve()
    pdf_path = Path(sys.argv[2]).resolve()
    html_path = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else pdf_path.with_suffix(".html")

    md_text = md_path.read_text(encoding="utf-8")
    h1_m = re.search(r"^#\s+(.+)$", md_text, re.M)
    footer_text = h1_m.group(1).strip() if h1_m else md_path.stem
    footer_text = footer_text.replace("\\", "\\\\").replace('"', '\\"')
    css_rendered = CSS.replace("__FOOTER_TEXT__", footer_text)
    body = md_to_html_body(md_text)
    full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>{html.escape(md_path.stem)}</title>
<style>{css_rendered}</style>
</head>
<body>
{body}
</body>
</html>
"""
    html_path.write_text(full_html, encoding="utf-8")
    cmd = [
        "/usr/bin/google-chrome",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True)
    print(f"Rendered HTML: {html_path}")
    print(f"Rendered PDF:  {pdf_path} ({pdf_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
