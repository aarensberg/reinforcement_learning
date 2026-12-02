"""Build the self-contained deck `presentation/presentation.html` from `deck.html`, the SVG figures and `script.md`.

The output has no external resource: figures are inlined as data URIs and the oral script (shown by the `N` key)
is embedded as JSON. Run with `uv run python presentation/build_deck.py` after `make_figures.py`.
"""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECTION = re.compile(r"^## (\d+) · (.+?) — (.+)$")


def inline(match: re.Match[str]) -> str:
    """Replace a `src="figures/x.svg"` attribute by the base64 data URI of the file."""
    data = (HERE / match.group(1)).read_bytes()
    return f'src="data:image/svg+xml;base64,{base64.b64encode(data).decode()}"'


def md_inline(text: str) -> str:
    """Escape `text` and render the few inline Markdown marks used in the script."""
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\[([^\]]+)\]", r'<span class="src">[\1]</span>', text)
    return text.replace("→", '<span class="arrow">→</span>')


def parse_script(path: Path) -> list[dict[str, str]]:
    """Split `script.md` into one entry per slide (title, duration, HTML body).

    Parsing stops at the first top-level `# ` heading after the slides (appendix such as likely questions),
    which is not shown in the deck.

    Raises
    ------
    ValueError
        If the slide numbers are not consecutive from 1.
    """
    notes: list[dict[str, str]] = []
    body: list[str] = []
    lines = path.read_text().splitlines()
    first = next(i for i, ln in enumerate(lines) if SECTION.match(ln))
    stop = next((i for i, ln in enumerate(lines) if i > first and ln.startswith("# ")), len(lines))
    for line in [*lines[:stop], "## 0 · end — end"]:
        if line.startswith("## ") and not SECTION.match(line):
            raise ValueError(f"script.md: malformed slide heading {line!r}")
        m = SECTION.match(line)
        if m:
            if notes:
                notes[-1]["html"] = render(body)
            body = []
            if m.group(2) != "end":
                notes.append({"n": m.group(1), "title": html.escape(m.group(2)), "duration": m.group(3)})
        elif notes:
            body.append(line)
    if [int(n["n"]) for n in notes] != list(range(1, len(notes) + 1)):
        raise ValueError("script.md: slides must be numbered 1, 2, 3, ...")
    return notes


def render(lines: list[str]) -> str:
    """Render paragraphs and one numbered list."""
    out: list[str] = []
    items = [re.sub(r"^\d+\.\s+", "", ln) for ln in lines if re.match(r"^\d+\.\s", ln)]
    out += [f"<p>{md_inline(ln)}</p>" for ln in lines if ln.strip() and not re.match(r"^\d+\.\s", ln)]
    if items:
        out.append("<ol>" + "".join(f"<li>{md_inline(i)}</li>" for i in items) + "</ol>")
    return "".join(out)


def build() -> Path:
    """Write the self-contained deck and return its path."""
    deck = (HERE / "deck.html").read_text()
    notes = parse_script(HERE / "script.md")
    n_slides = deck.count('<section class="slide')
    if len(notes) != n_slides:
        raise ValueError(f"{n_slides} slides but {len(notes)} script sections")
    deck = re.sub(r'src="(figures/[^"]+\.svg)"', inline, deck)
    payload = json.dumps(notes, ensure_ascii=False).replace("</", "<\\/")
    deck = deck.replace("<!--NOTES-->", f'<script type="application/json" id="notes-data">{payload}</script>')
    if re.search(r'(src|href)="(?!data:|#)', deck):
        raise ValueError("external resource left in the deck")
    out = HERE / "presentation.html"
    out.write_text(deck)
    return out


if __name__ == "__main__":
    print(build())
