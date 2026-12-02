#!/usr/bin/env python3
"""Shared line-location, crop and zoom geometry for OCR review crops.

Given the transcribed lines of a page (in order) and Tesseract word boxes for
the page image, find where each transcribed line sits on the page, then render
the full-width line crop (with red margin markers) and the close-up "zoom" of
the disputed span.

Robustness measures (each addresses a failure seen when line crops were
visually checked against the page scans):

* Tesseract is run with ``lat+grc`` on the inner page area (scanner borders
  cropped away), so Greek lines are recognised and bright white borders don't
  produce empty TSVs (:func:`run_tesseract`, :func:`needs_reocr`). A missing
  ``grc`` traineddata is an error, not a silent Latin-only fallback, and
  re-OCR results are cached per page image (stamped with its hash, written
  atomically; :func:`page_tess_lines`).
* Speck words and margin glyphs (``|``, ``}``, stray digits, marginal MS
  references) are trimmed from the ends of each Tesseract line, so line
  boxes cover the text block only (:func:`build_layout`).
* Two-column pages (parallel texts) are detected from a gutter where word
  starts line up across consecutive lines; merged lines are split into
  per-column segments and read column by column. The split layout is only
  used when it aligns better than the unsplit one.
* The apparatus / footnote block at the foot of the page is detected from a
  run of smaller lines (and a horizontal rule, if present); matches there are
  penalised and gap-filling never lands there.
* Transcribed lines are aligned to Tesseract lines with a monotonic global
  alignment (dynamic programming), so duplicate or near-duplicate short lines
  (repeated letter headings, ``Ex lib. XVII.`` / ``XVIII.``, shared citation
  prefixes, apparatus quotations) can't match out of order. One Tesseract
  line may absorb several consecutive transcribed lines (heading + verse
  merged on one printed line).
* Unmatched lines are filled one-to-one into the unmatched Tesseract lines
  between their matched neighbours, and only interpolated when that fails.
* Zoom windows are computed from word boxes, padded so edge letters, dot runs
  and line-final numerals aren't clipped, and suppressed for disputes that
  differ only in markup.
* Every located line carries a confidence (``high`` / ``medium`` / ``low``).

Only PIL and the standard library are required. Tesseract (with the ``lat``
and ``grc`` traineddata) is needed only for :func:`run_tesseract`.
"""

from __future__ import annotations

import argparse
import base64
import csv
import difflib
import functools
import hashlib
import io
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

# Inner page area (fractions of width/height) passed to Tesseract. Bright
# scanner borders outside it make Tesseract's binarisation fail.
INNER_BOX = (0.08, 0.04, 0.92, 0.96)
DEFAULT_LANG = "lat+grc"

TAG_RE = re.compile(
    r"<m>[^<]*</m>\s*|</?(?:head|v|i|gr|m|sic(?:\s+corr=\"[^\"]*\")?)>|<(?:ch\s+n=\"\d+\"|p|gap\s+reason=\"[^\"]*\")/>"
)
GREEK_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
_ALNUM_RE = re.compile(r"\w", re.UNICODE)

Box = Tuple[int, int, int, int]

# Alignment parameters.
MATCH_THRESHOLD = 0.45  # only matches above this similarity are allowed (they add to the score)
MIN_SIM = 0.30  # similarity pre-filter: clearly unrelated lines score 0 without a full diff
SHARE_PENALTY = 0.05  # cost of letting a 2nd transcribed line reuse a TSV line
APPARATUS_PENALTY = 0.30  # similarity penalty for TSV lines in the apparatus
HIGH_CONF_SIM = 0.70


# ---------------------------------------------------------------------------
# Text normalisation
# ---------------------------------------------------------------------------


def strip_tags(s: str) -> str:
    """Remove transcription markup (and marginal ``<m>`` notes)."""
    return TAG_RE.sub("", s)


def plain_text(s: str) -> str:
    """Markup-free text with collapsed whitespace and cosmetic spacing removed."""
    t = strip_tags(s)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([,.;:?!])", r"\1", t)
    return t


def match_key(s: str) -> str:
    """Aggressive normalisation for comparing transcriptions with OCR output."""
    t = unicodedata.normalize("NFKD", s)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.lower().replace("ſ", "s").replace("æ", "ae").replace("œ", "oe")
    t = t.replace("j", "i").replace("v", "u")
    t = re.sub(r"[^\w ]+", " ", t, flags=re.UNICODE)
    t = re.sub(r"_", " ", t)
    return re.sub(r"\s+", " ", t).strip()


@functools.lru_cache(maxsize=65536)
def _trigrams(s: str) -> frozenset:
    t = f"  {s} "
    return frozenset(t[k : k + 3] for k in range(len(t) - 2))


@functools.lru_cache(maxsize=262144)
def similarity(a: str, b: str) -> float:
    """difflib ratio of two match keys, with a cheap trigram pre-filter for unrelated lines."""
    if not a or not b:
        return 0.0
    if min(len(a), len(b)) / max(len(a), len(b)) < MIN_SIM / 2:
        return 0.0
    if len(a) >= 8 and len(b) >= 8:
        ta, tb = _trigrams(a), _trigrams(b)
        if 2 * len(ta & tb) / (len(ta) + len(tb)) < 0.12:
            return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def edge_similarity(short: str, long: str) -> float:
    """How well ``short`` matches the start or end of the longer ``long``."""
    if not short or len(long) < len(short):
        return 0.0
    st, lt = short.split(), long.split()
    k = len(st)
    if not k or len(lt) <= k:
        return 0.0
    best = 0.0
    for piece in (" ".join(lt[:k]), " ".join(lt[-k:])):
        best = max(best, difflib.SequenceMatcher(None, short, piece, autojunk=False).ratio())
    return best


def _markup_values(s: str) -> Tuple[List[str], List[str]]:
    return ([m.strip() for m in re.findall(r"<m>([^<]*)</m>", s)], re.findall(r'<ch\s+n="(\d+)"/>', s))


def is_tag_only_dispute(a: str, b: str) -> bool:
    """True if the two readings differ only in markup / cosmetic spacing.

    Differences in marginal numbers (``<m>``) or chapter numbers (``<ch n>``)
    are real disputes, not tag-only ones. They still get no zoom, because the
    number sits in the margin: the full-width line crop already shows it.
    """
    return plain_text(a) == plain_text(b) and _markup_values(a) == _markup_values(b)


def has_greek(s: str) -> bool:
    return bool(GREEK_RE.search(s))


# ---------------------------------------------------------------------------
# Tesseract TSV
# ---------------------------------------------------------------------------


def _mkline(words: List[dict]) -> dict:
    words = sorted(words, key=lambda w: w["l"])
    l = min(w["l"] for w in words)
    t = min(w["t"] for w in words)
    r = max(w["r"] for w in words)
    b = max(w["b"] for w in words)
    return {
        "l": l,
        "t": t,
        "r": r,
        "b": b,
        "cy": (t + b) / 2.0,
        "lh": max(1, b - t),
        "text": " ".join(w["text"] for w in words),
        "words": words,
    }


def parse_tsv(tsv_text: str, x_off: int = 0, y_off: int = 0) -> List[dict]:
    """Parse Tesseract TSV output into lines (each with its word boxes), top to bottom."""
    lines_map: Dict[Tuple[int, int, int, int], List[dict]] = {}
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
        txt = (row.get("text") or "").strip()
        if not txt:
            continue
        try:
            key = (
                int(row.get("page_num") or 1),
                int(row["block_num"]),
                int(row["par_num"]),
                int(row["line_num"]),
            )
            l = int(row["left"]) + x_off
            t = int(row["top"]) + y_off
            w = int(row["width"])
            h = int(row["height"])
            conf = float(row.get("conf") or -1)
        except (ValueError, KeyError, TypeError):
            continue
        lines_map.setdefault(key, []).append(
            {"text": txt, "l": l, "t": t, "r": l + w, "b": t + h, "conf": conf}
        )
    out = [_mkline(ws) for ws in lines_map.values()]
    out.sort(key=lambda x: x["cy"])
    return out


def load_tsv(path: Path) -> List[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return parse_tsv(path.read_text(encoding="utf-8", errors="replace"))


def _shift_tsv(tsv_text: str, x_off: int, y_off: int) -> str:
    out = []
    for i, ln in enumerate(tsv_text.splitlines()):
        cols = ln.split("\t")
        if i == 0 or len(cols) < 12:
            out.append(ln)
            continue
        try:
            cols[6] = str(int(cols[6]) + x_off)
            cols[7] = str(int(cols[7]) + y_off)
        except ValueError:
            pass
        out.append("\t".join(cols))
    return "\n".join(out) + "\n"


class TesseractError(RuntimeError):
    """Tesseract is missing, failed, or lacks a requested language."""


_LANG_ERROR_RE = re.compile(r"Failed loading language|Error opening data file|Could not initialize tesseract")


@functools.lru_cache(maxsize=8)
def available_langs(tesseract_bin: str = "tesseract") -> frozenset:
    """Languages Tesseract can load (``tesseract --list-langs``)."""
    try:
        out = subprocess.run([tesseract_bin, "--list-langs"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise TesseractError(f"cannot run {tesseract_bin}: {exc}") from exc
    lines = (out.stdout + "\n" + out.stderr).splitlines()
    return frozenset(ln.strip() for ln in lines[1:] if ln.strip() and " " not in ln.strip())


def _check_langs(lang: str, tesseract_bin: str) -> None:
    missing = [lg for lg in lang.split("+") if lg not in available_langs(tesseract_bin)]
    if missing:
        raise TesseractError(
            f"Tesseract has no traineddata for {', '.join(missing)} (needed for -l {lang}); "
            "install it (e.g. the tesseract-ocr-" + missing[0] + " package)"
        )


def run_tesseract(
    img: Image.Image,
    lang: str = DEFAULT_LANG,
    inner: Tuple[float, float, float, float] = INNER_BOX,
    psms: Sequence[str] = ("6", "3"),
    tesseract_bin: str = "tesseract",
    timeout: int = 180,
) -> Tuple[str, List[dict]]:
    """OCR the inner page area; returns (TSV in full-page coordinates, parsed lines).

    Raises TesseractError if Tesseract can't be run, times out, or lacks one of
    the requested languages (Tesseract itself only warns on stderr and falls
    back to the languages it has, which would silently drop Greek).
    Tries each page-segmentation mode in turn and keeps the richest result.
    """
    _check_langs(lang, tesseract_bin)
    w, h = img.size
    x0, y0 = int(w * inner[0]), int(h * inner[1])
    x1, y1 = int(w * inner[2]), int(h * inner[3])
    cropped = img.crop((x0, y0, x1, y1))
    if cropped.mode not in ("L", "RGB"):
        cropped = cropped.convert("RGB")
    env = dict(os.environ)
    env.setdefault("OMP_THREAD_LIMIT", "1")
    best: Tuple[str, List[dict]] = ("", [])
    with tempfile.NamedTemporaryFile(suffix=".png") as tf:
        cropped.save(tf.name)
        for psm in psms:
            try:
                proc = subprocess.run(
                    [tesseract_bin, tf.name, "stdout", "-l", lang, "--psm", psm, "tsv"],
                    capture_output=True, timeout=timeout, env=env,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise TesseractError(f"tesseract failed: {exc}") from exc
            err = proc.stderr.decode("utf-8", "replace")
            if proc.returncode != 0 or _LANG_ERROR_RE.search(err):
                raise TesseractError(f"tesseract -l {lang} failed: {err.strip()[:300]}")
            tsv = _shift_tsv(proc.stdout.decode("utf-8", "replace"), x0, y0)
            lines = parse_tsv(tsv)
            if len(lines) > len(best[1]):
                best = (tsv, lines)
            if len(lines) >= 3:
                break
    return best


def needs_reocr(page_texts: Iterable[str], tess_lines: List[dict]) -> bool:
    """True if the TSV is unusable: empty, too sparse, or missing Greek the page has."""
    texts = [t for t in page_texts if plain_text(t)]
    if not texts:
        return False
    if not tess_lines:
        return True
    if any(has_greek(t) for t in texts) and not any(has_greek(tl["text"]) for tl in tess_lines):
        return True
    if texts and len(tess_lines) < 0.5 * len(texts):
        return True
    return False


# ---------------------------------------------------------------------------
# Layout analysis: trimming, noise removal, columns, apparatus
# ---------------------------------------------------------------------------


def _alnum(s: str) -> int:
    return len(_ALNUM_RE.findall(s))


def _is_speck_word(w: dict) -> bool:
    """Punctuation-only glyphs and lone 1-2 char tokens that are typical scan noise."""
    n = _alnum(w["text"])
    if n == 0:
        return True
    return n <= 2 and w.get("conf", 100) < 30


def _median(vals: Sequence[float], default: float) -> float:
    vals = [v for v in vals if v > 0]
    return float(statistics.median(vals)) if vals else default


def _word_height(words: List[dict]) -> float:
    hs = [w["b"] - w["t"] for w in words if _alnum(w["text"]) >= 2]
    return _median(hs, _median([w["b"] - w["t"] for w in words], 1.0))


def _percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    k = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[k]


def _trim_line(words: List[dict], lh: float, block_l: float, block_r: float) -> List[dict]:
    """Drop margin glyphs / specks / marginalia from both ends of a line."""
    ws = sorted(words, key=lambda w: w["l"])
    big_gap = max(12.0, 0.8 * lh)

    def droppable(k: int, nb: int) -> bool:
        w = ws[k]
        # Gap to the nearest neighbour that has letters/digits (skip punctuation specks).
        step = 1 if nb > k else -1
        q = nb
        while 0 <= q + step < len(ws) and _alnum(ws[q]["text"]) == 0:
            q += step
        gap = (ws[q]["l"] - w["r"]) if q > k else (w["l"] - ws[q]["r"])
        n = _alnum(w["text"])
        if n == 0:
            return True  # punctuation-only glyph at a line end: '|', '}', ':', '’' ...
        outside = w["r"] < block_l - 0.5 * lh or w["l"] > block_r + 0.5 * lh
        if outside and gap >= big_gap:
            return True  # marginalia / MS reference / line number beyond the text block
        if n <= 2 and gap >= big_gap:
            return True  # stray 1-2 char token separated by a wide gap
        if _is_speck_word(w) and gap >= 0.5 * big_gap:
            return True
        return False

    while len(ws) >= 2 and droppable(0, 1):
        ws.pop(0)
    while len(ws) >= 2 and droppable(len(ws) - 1, len(ws) - 2):
        ws.pop()
    if len(ws) == 1 and _alnum(ws[0]["text"]) == 0:
        return []
    return ws


def _find_gutters(lines: List[dict], img_w: int, med_lh: float) -> List[Tuple[float, List[int]]]:
    """Find column gutters: x where word or line starts line up over >= 3 nearby lines.

    Returns (gutter_x, indices of the lines with a start at the gutter), one
    entry per vertical stretch.
    """
    tol = max(6.0, 0.006 * img_w)
    starts: List[Tuple[float, int]] = []
    for i, ln in enumerate(lines):
        ws = ln["words"]
        width = max(1, ln["r"] - ln["l"])
        for k in range(1, len(ws)):
            gap = ws[k]["l"] - ws[k - 1]["r"]
            x = ws[k]["l"]
            if gap >= max(10.0, 0.55 * med_lh) and ln["l"] + 0.2 * width < x < ln["r"] - 0.15 * width:
                if _alnum(ws[k]["text"]) >= 1:
                    starts.append((x, i))
    # Tesseract may also return the two columns as separate lines at the same height.
    for i, ln in enumerate(lines):
        for i2 in range(max(0, i - 3), min(len(lines), i + 4)):
            other = lines[i2]
            if i2 == i or other["r"] > ln["l"] - max(10.0, 0.55 * med_lh):
                continue
            overlap = min(ln["b"], other["b"]) - max(ln["t"], other["t"])
            if overlap >= 0.5 * min(ln["lh"], other["lh"]) and _alnum(ln["text"]) >= 2:
                starts.append((float(ln["l"]), i))
                break
    starts.sort()
    gutters: List[Tuple[float, List[int]]] = []
    used = set()
    for a in range(len(starts)):
        if a in used:
            continue
        group = [a]
        for b in range(a + 1, len(starts)):
            if starts[b][0] - starts[a][0] > 2 * tol:
                break
            group.append(b)
        line_ids = sorted({starts[g][1] for g in group})
        # Need >= 3 lines that are close together vertically (no big holes).
        runs: List[List[int]] = []
        for li in line_ids:
            if runs and li - runs[-1][-1] <= 2:
                runs[-1].append(li)
            else:
                runs.append([li])
        found = False
        for run in runs:
            if len(run) >= 3:
                xs = [starts[g][0] for g in group if starts[g][1] in run]
                gutters.append((statistics.median(xs), run))
                found = True
        if found:
            used.update(group)
    return gutters


def _split_columns(lines: List[dict], img_w: int, med_lh: float) -> Tuple[List[dict], bool]:
    """Split two-column regions into per-column segments, read column by column.

    Each region is a stretch of lines around a gutter. Lines spanning the
    gutter without a gap end a region. Above a region it may take in lines
    that are left-only (they are read first anyway); below it only right-only
    lines, plus anything on the same row as its last line. Adjacent regions
    form one block, read left column then right column. Segments get a
    ``col`` (0/1) and a ``block`` id.
    """
    gutters = _find_gutters(lines, img_w, med_lh)
    if not gutters:
        return lines, False
    tol = max(8.0, 0.008 * img_w)

    def has_gap(ln: dict, gx: float) -> bool:
        ws = ln["words"]
        return any(ws[k - 1]["r"] <= gx + tol and ws[k]["l"] >= gx - tol for k in range(1, len(ws)))

    def left_only(ln: dict, gx: float) -> bool:
        return ln["r"] <= gx + tol

    def right_only(ln: dict, gx: float) -> bool:
        return ln["l"] >= gx - tol

    def same_row(a: dict, b: dict) -> bool:
        return min(a["b"], b["b"]) - max(a["t"], b["t"]) >= 0.5 * min(a["lh"], b["lh"])

    def close(a: dict, b: dict) -> bool:
        return abs(a["cy"] - b["cy"]) < 4 * med_lh

    region_of: Dict[int, Tuple[float, int]] = {}
    rid = 0
    for gx, members in gutters:
        member_set = set(members)
        # Split the stretch at lines that cross the gutter without a gap.
        subruns: List[List[int]] = [[]]
        for k in range(members[0], members[-1] + 1):
            ln = lines[k]
            if has_gap(ln, gx) or left_only(ln, gx) or right_only(ln, gx):
                subruns[-1].append(k)
            elif subruns[-1]:
                subruns.append([])
        for sub in subruns:
            if sum(1 for k in sub if k in member_set) < 3:
                continue
            lo, hi = sub[0], sub[-1]
            while lo - 1 >= 0 and close(lines[lo - 1], lines[lo]) and (
                has_gap(lines[lo - 1], gx) or left_only(lines[lo - 1], gx) or same_row(lines[lo - 1], lines[lo])
            ):
                lo -= 1
            while hi + 1 < len(lines) and close(lines[hi + 1], lines[hi]) and (
                has_gap(lines[hi + 1], gx) or right_only(lines[hi + 1], gx) or same_row(lines[hi + 1], lines[hi])
            ):
                hi += 1
            for k in range(lo, hi + 1):
                region_of.setdefault(k, (gx, rid))
            rid += 1
    if not region_of:
        return lines, False

    out: List[dict] = []
    k = 0
    while k < len(lines):
        if k not in region_of:
            out.append(lines[k])
            k += 1
            continue
        # Adjacent regions (gutters found in separate stretches may differ a
        # little) form one block; a line spanning the gutter ends it.
        block = region_of[k][1]
        left: List[dict] = []
        right: List[dict] = []
        while k < len(lines) and k in region_of:
            gx = region_of[k][0]
            lw = [w for w in lines[k]["words"] if (w["l"] + w["r"]) / 2 < gx]
            rw = [w for w in lines[k]["words"] if (w["l"] + w["r"]) / 2 >= gx]
            for ws, col, dest in ((lw, 0, left), (rw, 1, right)):
                if ws:
                    seg = _mkline(ws)
                    seg["col"] = col
                    seg["block"] = block
                    dest.append(seg)
            k += 1
        out.extend(left)
        out.extend(right)
    return out, True


def _detect_rule(img: Image.Image, y_from: int, y_to: int, x_from: int, x_to: int, boxes: List[dict]) -> Optional[int]:
    """Find a thin horizontal rule between y_from and y_to that isn't inside a text line."""
    if img is None:
        return None
    x_from, x_to = max(0, x_from), min(img.width, x_to)
    y_from, y_to = max(0, y_from), min(img.height, y_to)
    if y_to - y_from < 3 or x_to - x_from < 50:
        return None
    gray = img.crop((x_from, y_from, x_to, y_to)).convert("L")
    cw = max(1, gray.width // 4)
    small = gray.resize((cw, gray.height), Image.Resampling.BOX)
    px = small.load()
    candidates = []
    for yy in range(small.height):
        run = best = 0
        for xx in range(cw):
            if px[xx, yy] < 150:
                run += 1
                best = max(best, run)
            else:
                run = 0
        if best >= 0.15 * cw:
            candidates.append(yy + y_from)
    if not candidates:
        return None
    # Thin band only, and not overlapping a text line box.
    bands: List[List[int]] = []
    for y in candidates:
        if bands and y - bands[-1][-1] <= 1:
            bands[-1].append(y)
        else:
            bands.append([y])
    for band in bands:
        if len(band) > 8:
            continue
        y = band[len(band) // 2]
        if any(b["t"] + 2 <= y <= b["b"] - 2 for b in boxes):
            continue
        return y
    return None


def _detect_apparatus(segs: List[dict], img: Optional[Image.Image], img_h: int, med_lh: float) -> Optional[float]:
    """y of the top of the apparatus/footnote block, or None if none detected."""
    body = [s for s in segs if _alnum(s["text"]) >= 3]
    if len(body) < 4:
        return None
    # Reference text height from the upper part of the text (the apparatus is at the
    # foot), capped so display headings on opening pages don't make the body "small".
    ref = min(_median([s["wh"] for s in body[: max(2, int(len(body) * 0.4))]], med_lh), 1.25 * med_lh)
    small = [s["wh"] < 0.8 * ref for s in body]
    # Maximal bottom run where >= 75% of lines are small (and >= 2 small lines).
    top_idx = None
    n_small = n_tot = 0
    for k in range(len(body) - 1, -1, -1):
        n_tot += 1
        n_small += 1 if small[k] else 0
        if small[k] and n_small >= 2 and n_small >= 0.75 * n_tot:
            top_idx = k
        if n_tot >= 4 and n_small < 0.5 * n_tot:
            break
    # Never split a row (two columns side by side) across the boundary.
    while top_idx is not None and top_idx < len(body) and top_idx > 0 and (
        min(body[top_idx]["b"], body[top_idx - 1]["b"]) - max(body[top_idx]["t"], body[top_idx - 1]["t"])
        > 0.25 * med_lh
    ):
        top_idx += 1
    if top_idx is None or top_idx < 2 or top_idx >= len(body):
        return None
    if body[top_idx]["cy"] < img_h * 0.15:
        return None
    app_top = float(body[top_idx]["t"])
    prev_b = body[top_idx - 1]["b"]
    if img is not None:
        xs_l = int(_percentile([s["l"] for s in body], 0.1))
        xs_r = int(_percentile([s["r"] for s in body], 0.9))
        rule = _detect_rule(img, int(prev_b), int(app_top), xs_l, xs_r, body)
        if rule is not None:
            return float(rule)
    return (prev_b + app_top) / 2.0


def build_layout(
    tess_lines: List[dict],
    img_w: int,
    img_h: int,
    img: Optional[Image.Image] = None,
    split_columns: bool = True,
) -> dict:
    """Clean Tesseract lines into text segments in reading order, plus page metrics."""
    if not tess_lines:
        return {"segs": [], "med_lh": max(30.0, img_h * 0.025), "block_l": img_w * 0.08,
                "block_r": img_w * 0.92, "apparatus_top": None, "columns": False}
    wh_all = [_word_height(tl["words"]) for tl in tess_lines]
    med_lh = _median([h for h, tl in zip(wh_all, tess_lines) if _alnum(tl["text"]) >= 4], _median(wh_all, 30.0))
    wide = [tl for tl in tess_lines if len(tl["words"]) >= 3]
    block_l = _percentile([tl["l"] for tl in wide], 0.25) if wide else img_w * 0.08
    block_r = _percentile([tl["r"] for tl in wide], 0.75) if wide else img_w * 0.92

    cleaned: List[dict] = []
    for tl in tess_lines:
        ws = [w for w in tl["words"] if w["r"] > w["l"] and w["b"] > w["t"]]
        if not ws:
            continue
        ws = _trim_line(ws, med_lh, block_l, block_r)
        if not ws:
            continue
        seg = _mkline(ws)
        n_alnum = _alnum(seg["text"])
        if n_alnum == 0:
            continue
        # Specks: tiny glyph clusters well below text height, or isolated 1-2 char
        # tokens in the outer margins.
        if seg["lh"] < 0.35 * med_lh and n_alnum <= 3:
            continue
        if n_alnum <= 2 and (seg["r"] < block_l - med_lh or seg["l"] > block_r + med_lh):
            continue
        cleaned.append(seg)
    cleaned.sort(key=lambda s: s["cy"])

    segs, has_cols = (_split_columns(cleaned, img_w, med_lh) if split_columns else (cleaned, False))
    for s in segs:
        s["wh"] = _word_height(s["words"])
        s["key"] = match_key(s["text"])
    app_top = _detect_apparatus(sorted(segs, key=lambda s: s["cy"]), img, img_h, med_lh)
    for s in segs:
        s["apparatus"] = bool(app_top is not None and s["cy"] > app_top)
    return {"segs": segs, "med_lh": med_lh, "block_l": block_l, "block_r": block_r,
            "apparatus_top": app_top, "columns": has_cols}


# ---------------------------------------------------------------------------
# Monotonic alignment
# ---------------------------------------------------------------------------


def _line_weight(key: str) -> float:
    return 0.3 + 0.7 * min(1.0, len(key) / 25.0)


def _match_score(pkey: str, seg: dict) -> Tuple[float, float]:
    """(alignment score or -inf, raw similarity) for transcribed line vs TSV segment."""
    skey = seg["key"]
    if not pkey or not skey:
        return float("-inf"), 0.0
    sim = similarity(pkey, skey)
    if len(skey) >= 1.3 * len(pkey) + 2:
        # Transcribed line may be part of a merged printed line (e.g. heading + verse).
        sim = max(sim, 0.8 * edge_similarity(pkey, skey))
    raw = sim
    if seg.get("apparatus"):
        sim -= APPARATUS_PENALTY
    if sim <= MATCH_THRESHOLD:
        return float("-inf"), raw
    return _line_weight(pkey) * (sim - MATCH_THRESHOLD), raw


def align_lines(
    page_keys: List[str], segs: List[dict], variants: Optional[List[List[str]]] = None
) -> Tuple[List[Optional[int]], List[float], float]:
    """Monotonic alignment of transcribed lines to layout segments.

    ``variants[i]`` optionally lists line i's own reading followed by other
    readings (e.g. the other OCR pass), used only if the line's own reading
    matches no segment at all. Returns (seg index or None per
    line, similarity per line, total score). Consecutive transcribed lines may
    map to the same segment.
    """
    n, m = len(page_keys), len(segs)
    NEG = float("-inf")
    S = [[NEG] * m for _ in range(n)]
    R = [[0.0] * m for _ in range(n)]
    for i, pk in enumerate(page_keys):
        alts = variants[i][1:] if variants else []
        for j, sg in enumerate(segs):
            S[i][j], R[i][j] = _match_score(pk, sg)
        # The other reading is only a fallback for lines whose own reading matches
        # nothing on the page (the card's crop follows the line's own reading).
        for ak in alts:
            if all(v == NEG for v in S[i]):
                for j, sg in enumerate(segs):
                    S[i][j], R[i][j] = _match_score(ak, sg)
    # D[i][j]: best for first i lines / first j segs. M[i][j]: line i-1 matched to seg j-1.
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    M = [[NEG] * (m + 1) for _ in range(n + 1)]
    Dp = [[0] * (m + 1) for _ in range(n + 1)]  # 0 skip line, 1 skip seg, 2 match
    Mp = [[0] * (m + 1) for _ in range(n + 1)]  # 0 from D[i-1][j-1], 1 shared from M[i-1][j]
    for j in range(1, m + 1):
        Dp[0][j] = 1
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = S[i - 1][j - 1]
            if s != NEG:
                a = D[i - 1][j - 1]
                b = M[i - 1][j] - SHARE_PENALTY if M[i - 1][j] != NEG else NEG
                if b > a:
                    M[i][j], Mp[i][j] = b + s, 1
                else:
                    M[i][j], Mp[i][j] = a + s, 0
            best, ptr = D[i - 1][j], 0
            if D[i][j - 1] > best:
                best, ptr = D[i][j - 1], 1
            if M[i][j] > best:
                best, ptr = M[i][j], 2
            D[i][j], Dp[i][j] = best, ptr
    assign: List[Optional[int]] = [None] * n
    sims = [0.0] * n
    i, j, in_m = n, m, False
    while i > 0 and j > 0:
        if in_m:
            assign[i - 1] = j - 1
            sims[i - 1] = R[i - 1][j - 1]
            if Mp[i][j] == 1:
                i -= 1  # shared: previous line also on seg j-1
                in_m = True
            else:
                i, j, in_m = i - 1, j - 1, False
            continue
        ptr = Dp[i][j]
        if ptr == 0:
            i -= 1
        elif ptr == 1:
            j -= 1
        else:
            in_m = True
    return assign, sims, D[n][m]


def _anchor_pitch(assign: List[Optional[int]], segs: List[dict], med_lh: float) -> float:
    """Median vertical distance per transcribed line between nearby matched lines."""
    known = [(i, segs[j]) for i, j in enumerate(assign) if j is not None]
    for max_gap in (3, 10):
        vals = []
        for (i1, s1), (i2, s2) in zip(known, known[1:]):
            if 0 < i2 - i1 <= max_gap and s1.get("col") == s2.get("col"):
                dy = (s2["cy"] - s1["cy"]) / (i2 - i1)
                if 0.8 * med_lh <= dy <= 4 * med_lh:
                    vals.append(dy)
        if vals:
            return _median(vals, 1.6 * med_lh)
    return 1.6 * med_lh


def _drop_inconsistent(
    assign: List[Optional[int]], sims: List[float], page_keys: List[str], segs: List[dict], med_lh: float
) -> None:
    """Unassign weak matches whose y is far from where the strong matches around them put the line.

    Strong matches (long lines, similarity >= HIGH_CONF_SIM) fix the page
    geometry; a weak match (short or garbled line) that lands several lines
    away from the position interpolated between its strong neighbours is
    almost always a coincidental match, so it is left to gap filling instead.
    """
    strong = [i for i, j in enumerate(assign)
              if j is not None and sims[i] >= HIGH_CONF_SIM and len(page_keys[i]) >= 10]
    if not strong:
        return
    strong_set = set(strong)
    pitch = _anchor_pitch([j if i in strong_set else None for i, j in enumerate(assign)], segs, med_lh)
    # A strong match far off the line through its strong neighbours (which agree
    # with each other) is a verbatim repeat elsewhere on the page, e.g. a quotation.
    for i in strong:
        j = assign[i]
        col = segs[j].get("col")
        prev_s = max((k for k in strong if k < i and assign[k] is not None and segs[assign[k]].get("col") == col), default=None)
        next_s = min((k for k in strong if k > i and assign[k] is not None and segs[assign[k]].get("col") == col), default=None)
        if prev_s is None or next_s is None or next_s - prev_s > 12:
            continue
        pc, nc = segs[assign[prev_s]]["cy"], segs[assign[next_s]]["cy"]
        if not (0.6 * pitch <= (nc - pc) / (next_s - prev_s) <= 1.6 * pitch):
            continue
        exp = pc + (nc - pc) * (i - prev_s) / (next_s - prev_s)
        if abs(segs[j]["cy"] - exp) > 3.0 * pitch:
            assign[i] = None
            sims[i] = 0.0
            strong_set.discard(i)
    strong = [i for i in strong if i in strong_set]
    for i, j in enumerate(assign):
        if j is None or i in strong_set:
            continue
        col = segs[j].get("col")
        prev_s = max((k for k in strong if k < i and segs[assign[k]].get("col") == col), default=None)
        next_s = min((k for k in strong if k > i and segs[assign[k]].get("col") == col), default=None)
        if prev_s is not None and next_s is not None:
            pc, nc = segs[assign[prev_s]]["cy"], segs[assign[next_s]]["cy"]
            exp = pc + (nc - pc) * (i - prev_s) / (next_s - prev_s)
            tol = 2.0 * pitch
        elif prev_s is not None and i - prev_s <= 8:
            exp = segs[assign[prev_s]]["cy"] + (i - prev_s) * pitch
            tol = 2.5 * pitch
        elif next_s is not None and next_s - i <= 8:
            exp = segs[assign[next_s]]["cy"] - (next_s - i) * pitch
            tol = 2.5 * pitch
        else:
            continue
        if abs(segs[j]["cy"] - exp) > tol:
            assign[i] = None
            sims[i] = 0.0


def _fill_gaps(
    assign: List[Optional[int]],
    page_keys: List[str],
    segs: List[dict],
    pitch: float,
    variants: Optional[List[List[str]]] = None,
) -> Dict[int, Tuple[int, float]]:
    """Assign runs of unmatched lines to the free segments between their matched neighbours.

    Monotonic; prefers one-to-one assignment, then text similarity, and (when
    the neighbours are in the same column) closeness to the y position
    interpolated from the neighbours. Segments far from that position are only
    used when the text agrees reasonably well.
    """
    n = len(assign)
    used = {j for j in assign if j is not None}
    extra: Dict[int, Tuple[int, float]] = {}
    i = 0
    while i < n:
        if assign[i] is not None:
            i += 1
            continue
        a = i
        while i < n and assign[i] is None:
            i += 1
        b = i  # run is [a, b)
        prev_j = assign[a - 1] if a > 0 else None
        next_j = assign[b] if b < n else None
        if prev_j is None and next_j is None:
            continue
        lo = prev_j + 1 if prev_j is not None else 0
        hi = next_j if next_j is not None else len(segs)
        cands = [j for j in range(lo, hi) if j not in used and not segs[j].get("apparatus")]
        run = list(range(a, b))
        if not cands:
            continue
        # Expected y of each line in the run.
        exp: List[Optional[float]] = []
        for li in run:
            if prev_j is not None and next_j is not None:
                if segs[prev_j].get("col") != segs[next_j].get("col"):
                    exp.append(None)
                    continue
                frac = (li - (a - 1)) / (b - (a - 1))
                exp.append(segs[prev_j]["cy"] + frac * (segs[next_j]["cy"] - segs[prev_j]["cy"]))
            elif prev_j is not None:
                exp.append(segs[prev_j]["cy"] + (li - (a - 1)) * pitch)
            else:
                exp.append(segs[next_j]["cy"] - (b - li) * pitch)
        NEG = float("-inf")
        nr, nc = len(run), len(cands)
        sc = [[NEG] * nc for _ in range(nr)]
        sims = [[0.0] * nc for _ in range(nr)]
        for x, li in enumerate(run):
            for y, j in enumerate(cands):
                keys = variants[li] if variants else [page_keys[li]]
                sim = max(similarity(k, segs[j]["key"]) for k in keys)
                sims[x][y] = sim
                if exp[x] is None:
                    sc[x][y] = 1.0 + sim
                    continue
                dist = abs(segs[j]["cy"] - exp[x]) / max(1.0, pitch)
                if dist > 1.0 + 3.0 * sim:
                    continue
                sc[x][y] = 1.0 + sim - 0.3 * dist
        T = [[0.0] * (nc + 1) for _ in range(nr + 1)]
        P = [[0] * (nc + 1) for _ in range(nr + 1)]
        for x in range(1, nr + 1):
            for y in range(1, nc + 1):
                best, ptr = T[x - 1][y], 0
                if T[x][y - 1] > best:
                    best, ptr = T[x][y - 1], 1
                if sc[x - 1][y - 1] != NEG and sc[x - 1][y - 1] > 0 and T[x - 1][y - 1] + sc[x - 1][y - 1] > best:
                    best, ptr = T[x - 1][y - 1] + sc[x - 1][y - 1], 2
                T[x][y], P[x][y] = best, ptr
        x, y = nr, nc
        while x > 0 and y > 0:
            if P[x][y] == 2:
                extra[run[x - 1]] = (cands[y - 1], sims[x - 1][y - 1])
                x, y = x - 1, y - 1
            elif P[x][y] == 0:
                x -= 1
            else:
                y -= 1
    return extra


_NO_SEG: dict = {}


def _seg_of(loc: dict, segs: List[dict]) -> dict:
    return segs[loc["seg"]] if loc.get("seg") is not None else _NO_SEG


def _text_extent(segs: List[dict], seg: dict, lay: dict) -> Tuple[float, float]:
    """x-extent of the text the segment belongs to: its column, or the main text block."""
    if seg.get("col") is not None:
        same = [s for s in segs if s.get("block") == seg.get("block") and s.get("col") == seg.get("col")]
    else:
        same = [s for s in segs if s.get("col") is None and not s.get("apparatus") and len(s["words"]) >= 3]
    if not same:
        return lay["block_l"], lay["block_r"]
    return (min(seg["l"], _percentile([s["l"] for s in same], 0.1)),
            max(seg["r"], _percentile([s["r"] for s in same], 0.95)))


def _column_extent(segs: List[dict], seg: dict) -> Tuple[float, float]:
    same = [s for s in segs if s.get("block") == seg.get("block") and s.get("col") == seg.get("col")]
    return min(s["l"] for s in same), max(s["r"] for s in same)


def locate_page_lines(
    page_texts: List[str],
    tess_lines: List[dict],
    img_w: int,
    img_h: int,
    img: Optional[Image.Image] = None,
    alt_texts: Optional[List[Optional[str]]] = None,
) -> List[dict]:
    """Locate every transcribed line of a page.

    ``alt_texts[i]``, if given, is another reading of line i (e.g. the other
    OCR pass). It helps when the two disagree on layout, e.g. one pass puts a
    heading on its own line and the other prints it with the verse it
    precedes.

    Returns one dict per input line: ``box`` (l, t, r, b), ``words`` (TSV word
    boxes of the matched segment, or ``[]``), ``text_l``/``text_r`` (x-extent
    of the text block or column the line is in), ``conf`` (``high``/``medium``/
    ``low``), ``method`` (``match``/``fill``/``interp``/``fallback``) and ``sim``.
    """
    n = len(page_texts)
    page_keys = [match_key(plain_text(t)) for t in page_texts]
    variants: List[List[str]] = []
    for i, pk in enumerate(page_keys):
        alt = alt_texts[i] if alt_texts and i < len(alt_texts) else None
        ak = match_key(plain_text(alt)) if alt else ""
        variants.append([pk, ak] if ak and ak != pk else [pk])
    best = None
    for split in (False, True):
        lay = build_layout(tess_lines, img_w, img_h, img=img, split_columns=split)
        if split and not lay["columns"]:
            break
        assign, sims, score = align_lines(page_keys, lay["segs"], variants)
        if best is None or score > best[3] + 1e-9:
            best = (lay, assign, sims, score)
    lay, assign, sims, _score = best
    segs = lay["segs"]
    med_lh = lay["med_lh"]
    # Key of the reading that matched (the alternative reading, if that matched better).
    match_keys = [
        page_keys[i] if assign[i] is None or _match_score(page_keys[i], segs[assign[i]])[0] != float("-inf")
        else variants[i][-1]
        for i in range(n)
    ]
    _drop_inconsistent(assign, sims, match_keys, segs, med_lh)
    extra = _fill_gaps(assign, page_keys, segs, _anchor_pitch(assign, segs, med_lh), variants)

    out: List[Optional[dict]] = [None] * n
    for i in range(n):
        j = assign[i]
        if j is not None:
            sg = segs[j]
            # Very short lines (headings, numerals) match too easily to be "high".
            conf = "high" if sims[i] >= HIGH_CONF_SIM and len(match_keys[i]) >= 6 else "medium"
            out[i] = {"box": (sg["l"], sg["t"], sg["r"], sg["b"]), "words": sg["words"], "conf": conf,
                      "method": "match", "sim": round(sims[i], 3), "seg": j,
                      "matched_alt": match_keys[i] != page_keys[i]}
        elif i in extra:
            j, s = extra[i]
            sg = segs[j]
            out[i] = {"box": (sg["l"], sg["t"], sg["r"], sg["b"]), "words": sg["words"],
                      "conf": "medium" if s >= 0.3 else "low", "method": "fill", "sim": round(s, 3), "seg": j}

    # Interpolate whatever is left from located neighbours.
    main_top = min((s["t"] for s in segs if not s.get("apparatus")), default=img_h * 0.08)
    app_top = lay["apparatus_top"]
    main_bot = app_top if app_top is not None else max((s["b"] for s in segs), default=img_h * 0.92)
    known = [i for i in range(n) if out[i] is not None]
    pitch = _anchor_pitch([out[i]["seg"] if out[i] is not None else None for i in range(n)], segs, med_lh)
    half = max(10, int(round(med_lh * 0.75)))
    for i in range(n):
        if out[i] is not None:
            continue
        prev_k = max((k for k in known if k < i), default=None)
        next_k = min((k for k in known if k > i), default=None)
        hl, hr = lay["block_l"], lay["block_r"]
        if prev_k is not None and next_k is not None:
            pc = (out[prev_k]["box"][1] + out[prev_k]["box"][3]) / 2.0
            nc = (out[next_k]["box"][1] + out[next_k]["box"][3]) / 2.0
            ps, ns = _seg_of(out[prev_k], segs), _seg_of(out[next_k], segs)
            if ps.get("col") == ns.get("col") and nc >= pc:
                cy = pc + (nc - pc) * (i - prev_k) / (next_k - prev_k)
                if ps.get("col") is not None:
                    hl, hr = _column_extent(segs, ps)
            else:
                # Column break between the neighbours: continue down the previous
                # column while the line still fits in the two-column block, else
                # count up from the top of the next column.
                down = pc + (i - prev_k) * pitch
                ref = ps if ps.get("col") is not None else ns
                bottom = max((s["cy"] for s in segs if s.get("block") is not None and s.get("block") == ref.get("block")),
                             default=main_bot)
                if ps.get("col") is not None and down <= bottom + 0.5 * pitch:
                    cy = down
                    hl, hr = _column_extent(segs, ps)
                elif ns.get("col") is not None:
                    cy = nc - (next_k - i) * pitch
                    hl, hr = _column_extent(segs, ns)
                else:
                    cy = min(down, main_bot - half)
            method = "interp"
        elif prev_k is not None:
            cy = (out[prev_k]["box"][1] + out[prev_k]["box"][3]) / 2.0 + (i - prev_k) * pitch
            cy = min(cy, main_bot - half)
            method = "interp"
        elif next_k is not None:
            cy = (out[next_k]["box"][1] + out[next_k]["box"][3]) / 2.0 - (next_k - i) * pitch
            cy = max(cy, img_h * 0.02 + half)
            method = "interp"
        else:
            top = main_top if segs else img_h * 0.08
            bot = main_bot if segs else img_h * 0.92
            cy = top + half + (bot - top - 2 * half) * (i / max(1, n - 1))
            method = "fallback"
        cy = max(half, min(img_h - half, cy))
        out[i] = {"box": (int(hl), int(cy - half), int(hr), int(cy + half)),
                  "words": [], "conf": "low", "method": method, "sim": 0.0, "seg": None,
                  "text_l": hl, "text_r": hr}
    for o in out:
        if "text_l" not in o:
            o["text_l"], o["text_r"] = _text_extent(segs, segs[o["seg"]], lay)
    return out  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_line_crop(img: Image.Image, box: Box, scale: float = 2.5) -> Image.Image:
    """Full-width crop around the line, upscaled, with red markers at the line centre."""
    w, h = img.size
    _, t, _, b = box
    lh = max(34, b - t)
    pad_y = int(lh * 1.4)
    y0 = max(0, t - pad_y)
    y1 = min(h, b + pad_y)
    crop = img.crop((0, y0, w, y1))
    if crop.mode != "RGB":
        crop = crop.convert("RGB")
    nw, nh = int(round(crop.width * scale)), int(round(crop.height * scale))
    up = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(up)
    cy_local = int(round(((t + b) / 2.0 - y0) * scale))
    tri = max(14, int(10 * scale))
    draw.polygon([(6, cy_local - tri // 2), (6 + tri, cy_local), (6, cy_local + tri // 2)], fill=(210, 20, 20))
    draw.polygon([(nw - 6, cy_local - tri // 2), (nw - 6 - tri, cy_local), (nw - 6, cy_local + tri // 2)], fill=(210, 20, 20))
    return up


def _word_spans(text: str) -> List[Tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\S+", text)]


def _is_dot_token(w: str) -> bool:
    core = w.strip("[]()⟨⟩")
    return bool(core) and not core.strip(_DOTS)


def _map_words_to_boxes(
    ref_words: List[str], tsv_words: List[dict], line_l: float, line_r: float,
    anchored: Optional[List[bool]] = None,
) -> List[Optional[Tuple[float, float]]]:
    """x-extent on the page for each transcribed word, via word-level alignment.

    Words Tesseract didn't see share the space between their located
    neighbours. Before the first or after the last located word they get a
    width estimated from the line's pixels per character, up to ``line_l`` /
    ``line_r``. Dots are never trusted to Tesseract (it reads a few of them,
    or none), so dot runs are always placed this way. If ``anchored`` is a
    list, it is filled with whether each word's position came from a TSV word
    of its own (exact match, or a one-to-one substitution).
    """
    rk = [match_key(w) or w for w in ref_words]
    tk = [match_key(w["text"]) or w["text"] for w in tsv_words]
    xs: List[Optional[Tuple[float, float]]] = [None] * len(rk)
    sm = difflib.SequenceMatcher(None, rk, tk, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                w = tsv_words[j1 + k]
                xs[i1 + k] = (w["l"], w["r"])
                if anchored is not None:
                    anchored[i1 + k] = True
        elif tag == "replace":
            # Spread the words over the TSV words' extent; dots take no share.
            x0 = min(w["l"] for w in tsv_words[j1:j2])
            x1 = max(w["r"] for w in tsv_words[j1:j2])
            ks = [k for k in range(i1, i2) if not _is_dot_token(ref_words[k])]
            if anchored is not None and len(ks) == j2 - j1:
                for k in ks:
                    anchored[k] = True
            total = sum(len(rk[k]) + 1 for k in ks) or 1
            acc = 0
            for k in ks:
                a = x0 + (x1 - x0) * acc / total
                acc += len(rk[k]) + 1
                b = x0 + (x1 - x0) * acc / total
                xs[k] = (a, b)
    for k, w in enumerate(ref_words):
        if _is_dot_token(w):
            xs[k] = None
    located = [(k, x) for k, x in enumerate(xs) if x is not None]
    if not located:
        return xs
    ppc = sum(x[1] - x[0] for _k, x in located) / max(1, sum(len(ref_words[k]) + 1 for k, _x in located))
    k = 0
    while k < len(xs):
        if xs[k] is not None:
            k += 1
            continue
        a = k
        while k < len(xs) and xs[k] is None:
            k += 1
        chars = sum(len(ref_words[q]) + 1 for q in range(a, k))
        right = xs[k][0] if k < len(xs) else None
        left = xs[a - 1][1] if a > 0 else None
        if left is None:
            left = max(line_l, right - ppc * chars)
        if right is None:
            right = min(line_r, left + ppc * chars)
        left, right = min(left, right), max(left, right)
        acc = 0
        for q in range(a, k):
            x0 = left + (right - left) * acc / chars
            acc += len(ref_words[q]) + 1
            xs[q] = (x0, left + (right - left) * acc / chars)
    return xs


_DOTS = ".·…"


def _ink_columns(img: Image.Image, x_from: float, x_to: float, y0: int, y1: int) -> Optional[Tuple[int, int]]:
    """Leftmost and rightmost columns with dark pixels in a horizontal band, or None."""
    x_from, x_to = max(0, int(x_from)), min(img.width, int(x_to))
    y0, y1 = max(0, y0), min(img.height, y1)
    if x_to - x_from < 3 or y1 - y0 < 3:
        return None
    band = img.crop((x_from, y0, x_to, y1)).convert("L")
    px = band.load()
    bg = sorted(px[x, y] for x in range(0, band.width, 4) for y in range(0, band.height, 4))
    thr = min(130, bg[len(bg) // 2] - 60)  # well below the paper tone
    dark = [x for x in range(band.width) if min(px[x, y] for y in range(band.height)) < thr]
    return (x_from + dark[0], x_from + dark[-1]) if dark else None


def zoom_window(
    img_w: int,
    img_h: int,
    loc: dict,
    ref: str,
    other: str,
    max_span_frac: float = 0.55,
    img: Optional[Image.Image] = None,
) -> Optional[Box]:
    """Page-pixel window for the close-up of the disputed span, or None.

    ``ref`` is the reading whose geometry was located (character offsets are
    taken from it); ``other`` is the competing reading. Returns None for
    markup-only disputes and for whole-line differences.
    """
    if not ref or not other or is_tag_only_dispute(ref, other):
        return None
    if loc.get("matched_alt"):
        ref, other = other, ref  # the line was found through the other reading: take offsets from it
    # Keep the printed spacing (". . ." stays a run of separate dots, as on the page).
    sa = re.sub(r"\s+", " ", strip_tags(ref)).strip()
    sb = re.sub(r"\s+", " ", strip_tags(other)).strip()
    sm = difflib.SequenceMatcher(None, sa, sb, autojunk=False)
    ops = [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
    # Ignore incidental spacing changes when there is a real difference; a dispute
    # about spacing alone (word division) still gets its close-up.
    real = [(i1, i2) for i1, i2, j1, j2 in ops if (sa[i1:i2] + sb[j1:j2]).strip()]
    diffs = real or [(i1, i2) for i1, i2, _j1, _j2 in ops]
    if not diffs or not sa:
        return None
    d0, d1 = diffs[0][0], max(diffs[-1][1], diffs[0][0] + 1)
    d1 = min(d1, len(sa))
    # A difference in the length of a dot run (". . . ." lacunae) can't be pinned
    # to one dot: widen the span to the whole run so the close-up shows all of it.
    e0, e1 = d0, d1
    while d0 > 0 and (sa[d0 - 1] in _DOTS or (sa[d0 - 1] == " " and d0 > 1 and sa[d0 - 2] in _DOTS)):
        d0 -= 1
    while d1 < len(sa) and (sa[d1] in _DOTS or (sa[d1] == " " and d1 + 1 < len(sa) and sa[d1 + 1] in _DOTS)):
        d1 += 1
    # A single full stop next to the difference is punctuation, not a run.
    dot_run = sum(sa[d0:d1].count(ch) for ch in _DOTS) >= 2 and (
        (d0, d1) != (e0, e1) or not sa[d0:d1].replace(" ", "").strip(_DOTS))
    if not dot_run:
        d0, d1 = e0, e1
    l, t, r, b = loc["box"]
    # Tesseract rarely reads dots, so the matched line box can stop where a dot
    # run starts: words it missed at either end may reach the text block's edge.
    edge_l = min(l, loc.get("text_l", l))
    edge_r = max(r, loc.get("text_r", r))
    # Word boxes only help if Tesseract read this line recognisably.
    words = (loc.get("words") or []) if loc.get("sim", 1.0) >= 0.5 else []
    if not (dot_run and words) and (d1 - d0) / len(sa) > max_span_frac:
        return None
    lh = max(34, b - t)
    pad = max(50, int(1.5 * lh))
    x0 = x1 = None
    if words:
        spans = _word_spans(sa)
        anchored = [False] * len(spans)
        xs = _map_words_to_boxes([s[2] for s in spans], words, 0, img_w, anchored)
        hit = [k for k, (s0, s1, _w) in enumerate(spans) if s1 > d0 and s0 < max(d1, d0 + 1)]
        if not hit:  # pure insertion between words
            hit = [k for k, (s0, s1, _w) in enumerate(spans) if s0 <= d0 <= s1] or []
        pts = [xs[k] for k in hit if xs[k] is not None]
        if pts:
            x0 = min(p[0] for p in pts)
            x1 = max(p[1] for p in pts)
            if dot_run and img is not None:
                # Dots are spaced unlike letters and Tesseract barely reads them: take
                # the run's extent from the ink between the nearest words it did read.
                toks = [sp[2] for sp in spans]
                lh_ = max(10, b - t)
                left_a = max((xs[k][1] for k in range(hit[0]) if anchored[k] and not _is_dot_token(toks[k])),
                             default=None)
                right_a = min((xs[k][0] for k in range(hit[-1] + 1, len(toks)) if anchored[k] and not _is_dot_token(toks[k])),
                              default=None)
                lo = left_a if left_a is not None else edge_l - lh_
                hi = right_a if right_a is not None else edge_r + lh_
                ink = _ink_columns(img, lo + 2, hi - 2, t, b)
                if ink:
                    # The run, plus the start/end of the words around it for orientation.
                    x0 = ink[0] if left_a is None else min(ink[0], left_a - lh_)
                    x1 = ink[1] if right_a is None else max(ink[1], right_a + lh_)
            if dot_run and x1 - x0 > 0.85 * max(1.0, max(edge_r, x1) - min(edge_l, x0)):
                return None  # the run fills the line: the line crop already shows all of it
    if x0 is None:
        span_w = max(100, r - l)
        x0 = l + span_w * max(0.0, (d0 - 6) / len(sa))
        x1 = l + span_w * min(1.0, (d1 + 6) / len(sa))
        if dot_run and img is not None:
            # Without usable word boxes, at least keep a run at the start/end of the line whole.
            lh_ = max(10, b - t)
            if not sa[d1:].strip(" " + _DOTS):
                ink = _ink_columns(img, x0, edge_r + lh_, t, b)
                if ink:
                    x1 = max(x1, ink[1])
            if not sa[:d0].strip(" " + _DOTS):
                ink = _ink_columns(img, edge_l - lh_, x1, t, b)
                if ink:
                    x0 = min(x0, ink[0])
    x0 = max(0, int(x0 - pad))
    x1 = min(img_w, int(x1 + pad))
    min_w = 8 * lh
    if x1 - x0 < min_w:
        cx = (x0 + x1) / 2.0
        x0 = max(0, int(cx - min_w / 2))
        x1 = min(img_w, int(cx + min_w / 2))
    y0 = max(0, t - int(lh * 0.7))
    y1 = min(img_h, b + int(lh * 0.7))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def render_zoom(img: Image.Image, window: Box, scale: int = 4) -> Image.Image:
    crop = img.crop(window)
    if crop.mode != "RGB":
        crop = crop.convert("RGB")
    return crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)


def jpeg_bytes(img: Image.Image, quality: int = 92) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def jpeg_data_url(img: Image.Image, quality: int = 92) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes(img, quality)).decode("ascii")


# ---------------------------------------------------------------------------
# Page-level convenience
# ---------------------------------------------------------------------------


def image_fingerprint(img: Image.Image) -> str:
    """Content hash of a page image (pixels, size and mode)."""
    h = hashlib.sha1(f"{img.mode}:{img.width}x{img.height}:".encode())
    h.update(img.tobytes())
    return h.hexdigest()


def _cache_stamp(img: Image.Image) -> dict:
    return {"image": image_fingerprint(img), "lang": DEFAULT_LANG, "inner": list(INNER_BOX)}


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read_cached_tsv(cache_path: Path, img: Image.Image) -> Optional[List[dict]]:
    """Lines from a cached ``lat+grc`` run, or None if absent or made from a different image/setup."""
    cache_path = Path(cache_path)
    stamp_path = cache_path.with_name(cache_path.name + ".json")
    if not (cache_path.is_file() and stamp_path.is_file()):
        return None
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if stamp != _cache_stamp(img):
        return None
    return load_tsv(cache_path)


def write_cached_tsv(cache_path: Path, img: Image.Image, tsv: str) -> None:
    """Atomically cache a TSV with a stamp of the image and OCR settings (stamp written last)."""
    cache_path = Path(cache_path)
    _atomic_write(cache_path, tsv)
    _atomic_write(cache_path.with_name(cache_path.name + ".json"), json.dumps(_cache_stamp(img)))


def page_tess_lines(
    page_texts: List[str],
    img: Image.Image,
    tsv_path: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    allow_ocr: bool = True,
) -> Tuple[List[dict], str]:
    """Load the best available Tesseract lines for a page.

    Uses ``cache_path`` (a previous ``lat+grc`` inner-area run of this exact
    image, see :func:`read_cached_tsv`) if valid, else ``tsv_path``; re-runs
    Tesseract when the TSV is unusable (:func:`needs_reocr`) and caches the
    result. ``cache_path`` must be unique per page image (e.g. keyed by work
    and page id); a stale or foreign cache entry is ignored and overwritten.
    Raises TesseractError if OCR is needed but Tesseract (or its ``grc``
    data) is unavailable; pass ``allow_ocr=False`` to use stored TSVs only.
    Returns (lines, source) with source in {"cache", "tsv", "ocr", "none"}.
    """
    if cache_path is not None:
        cached = read_cached_tsv(cache_path, img)
        if cached:
            return cached, "cache"
    lines = load_tsv(tsv_path) if tsv_path is not None else []
    if not needs_reocr(page_texts, lines) or not allow_ocr:
        return lines, ("tsv" if lines else "none")
    tsv, new_lines = run_tesseract(img)
    if new_lines and cache_path is not None:
        write_cached_tsv(cache_path, img, tsv)
    if new_lines:
        # The stored TSV was judged unusable; a stored Latin-only run often has
        # *more* (garbage) lines, so line counts are no guide here.
        return new_lines, "ocr"
    return lines, ("tsv" if lines else "none")


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Locate transcribed lines on a page image (debug helper).")
    ap.add_argument("image", type=Path)
    ap.add_argument("lines", type=Path, help="Text file with one transcribed line per row")
    ap.add_argument("--tsv", type=Path, help="Tesseract TSV for the page (full-page coordinates)")
    ap.add_argument("--ocr", action="store_true", help="Run Tesseract (lat+grc, inner area) instead of --tsv")
    args = ap.parse_args()
    img = Image.open(args.image)
    texts = [ln for ln in args.lines.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tess = run_tesseract(img)[1] if args.ocr else load_tsv(args.tsv) if args.tsv else []
    for k, (txt, loc) in enumerate(zip(texts, locate_page_lines(texts, tess, img.width, img.height, img)), 1):
        print(json.dumps({"line": k, "box": loc["box"], "conf": loc["conf"], "method": loc["method"],
                          "sim": loc["sim"], "text": txt[:60]}, ensure_ascii=False))


if __name__ == "__main__":
    _cli()
    sys.exit(0)
