"""
Export OCR results to HTML, TXT, and JSON formats.

Each format preserves the reading order (right-to-left columns, top-to-bottom)
and marks character confidence levels appropriately.
"""

import json
import html as html_lib
from datetime import datetime

from .ocr_engine import OCRResult, CharResult


class Exporter:
    """Export OCR results in various formats."""

    @staticmethod
    def to_html(result: OCRResult) -> str:
        """
        Export to a styled HTML document.

        - Total character count at top
        - Normal characters in black
        - Uncertain characters highlighted in yellow
        - Unreadable characters shown as ○ in red
        - Columns separated by line breaks
        """
        chars_by_status = _count_by_status(result)

        html_parts = [
            '<!DOCTYPE html>',
            '<html lang="ko">',
            '<head>',
            '<meta charset="UTF-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
            f'<title>OCR Result - {html_lib.escape(result.filename)}</title>',
            '<style>',
            'body { font-family: "Noto Serif CJK KR", "Source Han Serif", '
            '"Batang", "SimSun", "MS Mincho", serif; '
            'margin: 2rem; background: #fafafa; color: #222; line-height: 2; }',
            '.header { background: #fff; padding: 1.5rem; border-radius: 8px; '
            'box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 2rem; }',
            '.header h1 { margin: 0 0 0.5rem 0; font-size: 1.4rem; }',
            '.stats { display: flex; gap: 1.5rem; flex-wrap: wrap; }',
            '.stat { padding: 0.5rem 1rem; border-radius: 4px; font-size: 0.95rem; }',
            '.stat-total { background: #e3f2fd; color: #1565c0; font-weight: bold; }',
            '.stat-normal { background: #e8f5e9; color: #2e7d32; }',
            '.stat-uncertain { background: #fff8e1; color: #f57f17; }',
            '.stat-unreadable { background: #fce4ec; color: #c62828; }',
            '.page { background: #fff; padding: 2rem; border-radius: 8px; '
            'box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 1.5rem; }',
            '.page-title { font-size: 1.1rem; color: #666; margin-bottom: 1rem; '
            'padding-bottom: 0.5rem; border-bottom: 1px solid #eee; }',
            '.column { margin-bottom: 1rem; font-size: 1.3rem; letter-spacing: 0.05em; }',
            '.column-label { font-size: 0.75rem; color: #999; margin-bottom: 0.25rem; }',
            '.char-normal { color: #222; }',
            '.char-uncertain { background-color: #fff176; color: #222; '
            'padding: 0 2px; border-radius: 2px; }',
            '.char-unreadable { color: #e53935; font-weight: bold; }',
            '.legend { margin-top: 2rem; padding: 1rem; background: #fff; '
            'border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); font-size: 0.9rem; }',
            '.legend-item { display: inline-block; margin-right: 1.5rem; }',
            '</style>',
            '</head>',
            '<body>',
        ]

        # Header with stats
        html_parts.append('<div class="header">')
        html_parts.append(f'<h1>OCR 결과: {html_lib.escape(result.filename)}</h1>')
        html_parts.append('<div class="stats">')
        html_parts.append(
            f'<span class="stat stat-total">총 글자수: {result.total_chars}</span>')
        html_parts.append(
            f'<span class="stat stat-normal">정상 판독: {chars_by_status["normal"]}</span>')
        html_parts.append(
            f'<span class="stat stat-uncertain">불확실: {chars_by_status["uncertain"]}</span>')
        html_parts.append(
            f'<span class="stat stat-unreadable">판독불가: {chars_by_status["unreadable"]}</span>')
        html_parts.append('</div>')
        html_parts.append('</div>')

        # Pages
        for page in result.pages:
            html_parts.append('<div class="page">')
            if result.total_pages > 1:
                html_parts.append(
                    f'<div class="page-title">페이지 {page.page_number} '
                    f'(글자수: {page.total_chars})</div>')

            for col in page.columns:
                html_parts.append('<div class="column">')
                html_parts.append(
                    f'<div class="column-label">제{col.column_index + 1}행</div>')

                for char_result in col.characters:
                    c = html_lib.escape(char_result.char)
                    css_class = f'char-{char_result.status}'
                    title = f'신뢰도: {char_result.confidence:.0f}%'
                    if char_result.status == 'unreadable' and char_result.original_char:
                        title += f' (원본 추정: {html_lib.escape(char_result.original_char)})'
                    html_parts.append(
                        f'<span class="{css_class}" title="{title}">{c}</span>')

                html_parts.append('</div>')

            html_parts.append('</div>')

        # Legend
        html_parts.append('<div class="legend">')
        html_parts.append('<strong>범례:</strong> ')
        html_parts.append(
            '<span class="legend-item"><span class="char-normal">漢</span> 정상 판독</span>')
        html_parts.append(
            '<span class="legend-item"><span class="char-uncertain">漢</span> 불확실 (노란색)</span>')
        html_parts.append(
            '<span class="legend-item"><span class="char-unreadable">○</span> 판독불가</span>')
        html_parts.append('</div>')

        html_parts.append('</body>')
        html_parts.append('</html>')

        return '\n'.join(html_parts)

    @staticmethod
    def to_txt(result: OCRResult) -> str:
        """
        Export to plain text.

        - Total character count at top
        - Columns separated by newlines
        - Uncertain characters marked with [?] after
        - Unreadable characters shown as ○
        """
        lines = []
        lines.append(f"=== OCR 결과: {result.filename} ===")
        lines.append(f"총 글자수: {result.total_chars}")
        lines.append("")

        for page in result.pages:
            if result.total_pages > 1:
                lines.append(f"--- 페이지 {page.page_number} (글자수: {page.total_chars}) ---")
                lines.append("")

            for col in page.columns:
                col_text = ""
                for char_result in col.characters:
                    col_text += char_result.char
                    if char_result.status == 'uncertain':
                        col_text += '[?]'

                lines.append(col_text)

            lines.append("")

        # Summary
        chars_by_status = _count_by_status(result)
        lines.append("--- 요약 ---")
        lines.append(f"정상 판독: {chars_by_status['normal']}")
        lines.append(f"불확실: {chars_by_status['uncertain']}")
        lines.append(f"판독불가 (○): {chars_by_status['unreadable']}")

        return '\n'.join(lines)

    @staticmethod
    def to_json(result: OCRResult) -> str:
        """
        Export to structured JSON.

        Includes full character-level data with confidence scores.
        """
        data = result.to_dict()
        data["exported_at"] = datetime.now().isoformat()
        data["summary"] = _count_by_status(result)
        return json.dumps(data, ensure_ascii=False, indent=2)


def _count_by_status(result: OCRResult) -> dict:
    """Count characters by status."""
    counts = {"normal": 0, "uncertain": 0, "unreadable": 0}
    for page in result.pages:
        for col in page.columns:
            for char in col.characters:
                if char.status in counts:
                    counts[char.status] += 1
    return counts
