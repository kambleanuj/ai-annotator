"""Helpers for user-defined labels: name/color validation, default colors and
the simple import/export formats.

There are no label *names* in this file (or anywhere in the code). The only
built-in data is a palette of display colors used when the user doesn't pick one.
"""

import json
import re

HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")

# 20 visually distinct colors (Kelly / Tableau inspired). Colors only, no names.
PALETTE = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#bfef45", "#fabed4", "#469990",
    "#dcbeff", "#9a6324", "#fffac8", "#800000", "#aaffc3",
    "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#ffe119",
]


class LabelFormatError(ValueError):
    """Import file could not be parsed. Message is shown to the user."""


def normalize_name(name: str) -> str:
    """Trim and collapse whitespace; reject empty or over-long names."""
    cleaned = " ".join(name.split())
    if not cleaned:
        raise ValueError("Label name must not be empty.")
    if len(cleaned) > 100:
        raise ValueError("Label name must be at most 100 characters.")
    return cleaned


MAX_SYNONYMS = 10


def normalize_synonyms(synonyms: list[str], name: str) -> list[str]:
    """Clean a label's synonyms: trimmed, unique (case-insensitive), not the name itself, at most 10."""
    out: list[str] = []
    seen = {name.lower()}
    for s in synonyms:
        cleaned = " ".join(str(s).split())
        if not cleaned or cleaned.lower() in seen:
            continue
        if len(cleaned) > 100:
            raise ValueError("A synonym must be at most 100 characters.")
        seen.add(cleaned.lower())
        out.append(cleaned)
    if len(out) > MAX_SYNONYMS:
        raise ValueError(f"At most {MAX_SYNONYMS} synonyms per label.")
    return out


def normalize_color(color: str) -> str:
    if not HEX_COLOR.match(color):
        raise ValueError("Color must look like #rrggbb.")
    return color.lower()


def next_color(used: list[str]) -> str:
    """First palette color not used yet; cycles when all are taken."""
    used_set = {c.lower() for c in used}
    for c in PALETTE:
        if c not in used_set:
            return c
    return PALETTE[len(used) % len(PALETTE)]


def parse_label_file(text: str) -> list[tuple[str, str | None, list[str]]]:
    """Parse an uploaded label list into (name, color or None, synonyms) tuples.

    Accepted formats:
    - JSON: ["cat", "dog"]  or  [{"name": "cat", "color": "#ff0000", "synonyms": ["kitten"]}, ...]
            or {"labels": [...same...]}
    - Text: one label per line, optionally "name,#rrggbb". Blank lines and
            lines starting with "#" followed by a space are ignored.
      (A YOLO `classes.txt` is a valid text file.)
    """
    stripped = text.strip()
    if not stripped:
        raise LabelFormatError("The file is empty.")

    if stripped[0] in "[{":
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as e:
            raise LabelFormatError(f"Invalid JSON: {e.msg} (line {e.lineno}).") from e
        if isinstance(data, dict):
            data = data.get("labels")
        if not isinstance(data, list):
            raise LabelFormatError('JSON must be a list or an object with a "labels" list.')
        out: list[tuple[str, str | None, list[str]]] = []
        for item in data:
            if isinstance(item, str):
                out.append((item, None, []))
            elif isinstance(item, dict) and isinstance(item.get("name"), str):
                color = item.get("color")
                syn = item.get("synonyms")
                syn = [x for x in syn if isinstance(x, str)] if isinstance(syn, list) else []
                out.append((item["name"], color if isinstance(color, str) else None, syn))
            else:
                raise LabelFormatError("Each JSON entry must be a string or {\"name\": ..., \"color\": ...}.")
        return out

    out = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line or line.startswith("# "):
            continue
        if "," in line:
            name, _, color = line.rpartition(",")
            color = color.strip()
            if HEX_COLOR.match(color):
                out.append((name.strip(), color, []))
                continue
        out.append((line, None, []))
    return out
