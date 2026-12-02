#!/usr/bin/env python3
"""Diff Pass A vs Pass B transcriptions, run S0 checks, and prep blind crop adjudication items."""

from __future__ import annotations

import difflib
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

import line_locator

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("OCR_WORK_DIR", "."))
WORK_TAG = sys.argv[2] if len(sys.argv) > 2 else "dgr"
MANIFEST = BASE / f"manifest/pages_{WORK_TAG}.jsonl"
H_DIR = BASE / f"data/reads/{WORK_TAG}/H"
O_DIR = BASE / f"data/reads/{WORK_TAG}/O"
TESS_DIR = Path(os.environ.get("OCR_TESS_DIR", BASE / "data/tess"))
# Cache for pages re-OCR'd with `lat+grc` on the inner page area (see line_locator.page_tess_lines),
# one subdirectory per work: several works in one BASE reuse page ids like p001.
TESS_CACHE_DIR = Path(os.environ.get("OCR_TESS_CACHE_DIR", BASE / "data/tess_latgrc")) / WORK_TAG
ADJ_DIR = BASE / f"data/adj/{WORK_TAG}"
ITEMS_DIR = ADJ_DIR / "items"
CROPS_DIR = ADJ_DIR / "crops"

TAG_RE = re.compile(r"</?(?:head|v|i|gr|m|sic(?:\s+corr=\"[^\"]*\")?)>|<(?:ch\s+n=\"\d+\"|p|gap\s+reason=\"[^\"]*\")/>")


def strip_tags(s: str) -> str:
    return TAG_RE.sub("", s)


def norm_nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s.rstrip("\r\n")).strip()


def norm_cosmetic(s: str) -> str:
    # Normalize spaces around punctuation and double spaces
    t = re.sub(r"\s+([,.;:?!])", r"\1", s)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def check_balanced_tags(line: str) -> List[str]:
    errs = []
    for tag in ("head", "v", "i", "gr", "sic"):
        opens = len(re.findall(rf"<{tag}(?:\s+[^>]*)?>", line))
        closes = len(re.findall(rf"</{tag}>", line))
        if opens != closes:
            errs.append(f"unbalanced <{tag}> ({opens} vs {closes})")
    return errs


def classify_diff(a: str, b: str) -> str:
    if a == b:
        return "AGREE"
    if norm_cosmetic(a) == norm_cosmetic(b):
        return "S4_COSMETIC"
    sa, sb = strip_tags(a), strip_tags(b)
    if norm_cosmetic(sa) == norm_cosmetic(sb):
        # Markup-only difference
        # Check if <ch> or <head> differs -> S0/S2
        if re.findall(r"<ch\s+n=\"\d+\"/>", a) != re.findall(r"<ch\s+n=\"\d+\"/>", b):
            return "S0_STRUCTURAL"
        return "S2_MAJOR"
    # Strip punctuation & case to check letter-level diff
    la = re.sub(r"[^\w]", "", sa, flags=re.UNICODE)
    lb = re.sub(r"[^\w]", "", sb, flags=re.UNICODE)
    if la.lower() == lb.lower():
        return "S3_MINOR"
    # Check u/v or i/j only
    uv_a = la.lower().replace("v", "u").replace("j", "i").replace("æ", "ae").replace("œ", "oe")
    uv_b = lb.lower().replace("v", "u").replace("j", "i").replace("æ", "ae").replace("œ", "oe")
    if uv_a == uv_b:
        return "S2_MAJOR"
    return "S1_WORD"


def page_tess(pid: str, page_texts: List[str], img: Image.Image) -> List[dict]:
    """Tesseract lines (with word boxes) for a page, top to bottom.

    Uses the stored TSV, or re-runs Tesseract (lat+grc, inner page area) when
    it is empty, too sparse, or lacks Greek that the page has; the re-OCR is
    cached in TESS_CACHE_DIR, stamped with the page image's hash.
    """
    tess_lines, _src = line_locator.page_tess_lines(
        page_texts, img, TESS_DIR / f"{pid}.tsv", TESS_CACHE_DIR / f"{pid}.tsv"
    )
    return tess_lines


def page_readings(recs: List[dict]) -> Tuple[List[str], List[Optional[str]]]:
    """Per aligned line: the reading to locate (Pass B, else A) and the other pass's reading if different."""
    texts = [rec["o"] or rec["h"] for rec in recs]
    alts = [rec["h"] if rec["o"] and rec["h"] and rec["h"] != rec["o"] else None for rec in recs]
    return texts, alts


def locate_page(pid: str, recs: List[dict], img: Image.Image) -> List[dict]:
    """Locate every aligned line of a page (see line_locator.locate_page_lines)."""
    texts, alts = page_readings(recs)
    tess_lines = page_tess(pid, texts, img)
    return line_locator.locate_page_lines(texts, tess_lines, img.width, img.height, img, alt_texts=alts)


def save_line_crop(img: Image.Image, bbox: Tuple[int, int, int, int], out_path: Path, scale: float = 2.5) -> None:
    """Full-width 2.5x crop around the line, with red triangles in both margins at the line centre."""
    line_locator.render_line_crop(img, bbox, scale=scale).save(out_path, format="JPEG", quality=92)


def save_diff_zoom(img: Image.Image, loc: dict, ref: str, other: str, out_path: Path) -> bool:
    """Save a 4x close-up of the span where `ref` (the located reading) differs from `other`.

    Returns False (no zoom) for markup-only disputes and whole-line differences.
    """
    window = line_locator.zoom_window(img.width, img.height, loc, ref, other, img=img)
    if window is None:
        return False
    line_locator.render_zoom(img, window).save(out_path, format="JPEG", quality=93)
    return True


def make_synthetic_s1(line: str, rng: random.Random) -> Optional[str]:
    """Create a realistic 1-char Latin OCR corruption on an agreed line for QA monitoring."""
    swaps = [("u", "n"), ("n", "u"), ("t", "l"), ("b", "t"), ("i", "l"), ("c", "e"), ("q", "g"), ("a", "o")]
    # Pick a plain Latin word outside tags
    parts = re.split(r"(<[^>]+>)", line)
    word_locs = []
    for pi, part in enumerate(parts):
        if part.startswith("<"):
            continue
        for m in re.finditer(r"\b[a-z]{5,}\b", part):
            word_locs.append((pi, m.start(), m.end(), m.group(0)))
    rng.shuffle(word_locs)
    for pi, s, e, w in word_locs:
        for src, dst in swaps:
            idx = w.find(src, 1, len(w) - 1)
            if idx != -1:
                nw = w[:idx] + dst + w[idx + 1 :]
                if nw != w:
                    parts[pi] = parts[pi][:s] + nw + parts[pi][e:]
                    return "".join(parts)
    return None


def main() -> None:
    ITEMS_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    pages = [json.loads(ln) for ln in MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(20261129)

    summary = {
        "work": WORK_TAG,
        "pages": len(pages),
        "total_lines": 0,
        "agree": 0,
        "s4_cosmetic": 0,
        "s3_minor": 0,
        "s2_major": 0,
        "s1_word": 0,
        "s0_structural": 0,
        "planted_s1": 0,
        "low_conf_crops": 0,
        "per_page": {},
    }
    key_records = {}
    alignment_dump = {}
    locs_by_page: Dict[str, List[dict]] = {}
    agreed_candidates = []

    for p in pages:
        pid = p["id"]
        h_path = H_DIR / f"{pid}.txt"
        o_path = O_DIR / f"{pid}.txt"
        assert h_path.exists(), f"Missing Pass A: {h_path}"
        assert o_path.exists(), f"Missing Pass B: {o_path}"

        h_lines = [norm_nfc(ln) for ln in h_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        o_lines = [norm_nfc(ln) for ln in o_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        # Align Pass A and Pass B using stripped text as key
        h_keys = [strip_tags(x) for x in h_lines]
        o_keys = [strip_tags(x) for x in o_lines]
        sm = difflib.SequenceMatcher(None, h_keys, o_keys, autojunk=False)

        aligned: List[dict] = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for hi, oi in zip(range(i1, i2), range(j1, j2)):
                    aligned.append({"h": h_lines[hi], "o": o_lines[oi], "hi": hi, "oi": oi})
            elif tag == "replace":
                m = max(i2 - i1, j2 - j1)
                for k in range(m):
                    hl = h_lines[i1 + k] if i1 + k < i2 else ""
                    ol = o_lines[j1 + k] if j1 + k < j2 else ""
                    hi = i1 + k if i1 + k < i2 else None
                    oi = j1 + k if j1 + k < j2 else None
                    aligned.append({"h": hl, "o": ol, "hi": hi, "oi": oi})
            elif tag == "delete":
                for hi in range(i1, i2):
                    aligned.append({"h": h_lines[hi], "o": "", "hi": hi, "oi": None})
            elif tag == "insert":
                for oi in range(j1, j2):
                    aligned.append({"h": "", "o": o_lines[oi], "hi": None, "oi": oi})

        img = Image.open(p["path"])
        img.load()
        img_h = img.height
        # Locate all aligned lines at once (monotonic page-level alignment), so
        # duplicate short lines and apparatus quotations can't match out of order.
        page_texts, page_alts = page_readings(aligned)
        tess_lines = page_tess(pid, page_texts, img)
        page_locs = line_locator.locate_page_lines(
            page_texts, tess_lines, img.width, img.height, img, alt_texts=page_alts
        )
        locs_by_page[pid] = page_locs

        page_items = []
        page_stats = {"h_lines": len(h_lines), "o_lines": len(o_lines), "aligned": len(aligned), "disputes": 0, "tess_body_lines": len([t for t in tess_lines if img_h * 0.085 < t["cy"] < img_h * 0.92])}
        item_seq = 0

        for idx, rec in enumerate(aligned):
            h_txt, o_txt = rec["h"], rec["o"]
            summary["total_lines"] += 1
            h_tag_err = check_balanced_tags(h_txt)
            o_tag_err = check_balanced_tags(o_txt)
            if not h_txt or not o_txt or h_tag_err or o_tag_err:
                tier = "S0_STRUCTURAL"
            else:
                tier = classify_diff(h_txt, o_txt)

            rec["line_idx"] = idx
            rec["tier"] = tier
            rec["tag_errors"] = {"H": h_tag_err, "O": o_tag_err}

            if tier == "AGREE":
                summary["agree"] += 1
                if len(strip_tags(h_txt)) > 25 and "<head>" not in h_txt:
                    agreed_candidates.append((pid, idx, len(aligned), h_txt, p["path"]))
            elif tier == "S4_COSMETIC":
                summary["s4_cosmetic"] += 1
            else:
                summary[tier.lower()] += 1
                item_seq += 1
                item_id = f"{pid}-{item_seq:02d}"
                rec["item_id"] = item_id
                page_stats["disputes"] += 1

                loc = page_locs[idx]
                crop_path = CROPS_DIR / f"{item_id}.jpg"
                save_line_crop(img, loc["box"], crop_path)
                if loc["conf"] == "low":
                    summary["low_conf_crops"] += 1

                zoom_path = CROPS_DIR / f"{item_id}_zoom.jpg"
                has_zoom = False
                if h_txt and o_txt:
                    # Character offsets come from the reading the crop was located with (O).
                    has_zoom = save_diff_zoom(img, loc, o_txt, h_txt, zoom_path)

                # Blind randomized A/B order
                if rng.random() < 0.5:
                    a_txt, b_txt, a_src, b_src = h_txt, o_txt, "H", "O"
                else:
                    a_txt, b_txt, a_src, b_src = o_txt, h_txt, "O", "H"

                page_items.append({
                    "id": item_id,
                    "line_idx": idx,
                    "tier": tier,
                    "crop": str(crop_path),
                    "zoom": str(zoom_path) if has_zoom else None,
                    "A": a_txt,
                    "B": b_txt,
                })
                key_records[item_id] = {
                    "page": pid,
                    "line_idx": idx,
                    "tier": tier,
                    "planted": False,
                    "A_src": a_src,
                    "B_src": b_src,
                    "A_text": a_txt,
                    "B_text": b_txt,
                    "crop": str(crop_path),
                    "zoom": str(zoom_path) if has_zoom else None,
                    "crop_conf": loc["conf"],
                }

        alignment_dump[pid] = aligned
        summary["per_page"][pid] = page_stats
        # Store page_items temporarily to inject planted S1 items
        p["_items"] = page_items

    # Inject up to 6 planted S1 items spread across pages
    rng.shuffle(agreed_candidates)
    planted_pages = set()
    planted_count = 0
    page_by_id = {p["id"]: p for p in pages}
    for pid, idx, total_lines, good_txt, img_path in agreed_candidates:
        if planted_count >= 6:
            break
        if pid in planted_pages:
            continue
        bad_txt = make_synthetic_s1(good_txt, rng)
        if not bad_txt:
            continue
        planted_pages.add(pid)
        planted_count += 1
        summary["planted_s1"] += 1

        p = page_by_id[pid]
        img = Image.open(img_path)
        img.load()
        loc = locs_by_page[pid][idx]
        item_num = len(p["_items"]) + 1
        item_id = f"{pid}-{item_num:02d}"
        crop_path = CROPS_DIR / f"{item_id}.jpg"
        save_line_crop(img, loc["box"], crop_path)
        zoom_path = CROPS_DIR / f"{item_id}_zoom.jpg"
        has_zoom = save_diff_zoom(img, loc, good_txt, bad_txt, zoom_path)

        if rng.random() < 0.5:
            a_txt, b_txt, truth = good_txt, bad_txt, "A"
        else:
            a_txt, b_txt, truth = bad_txt, good_txt, "B"

        p["_items"].append({
            "id": item_id,
            "line_idx": idx,
            "tier": "S1_WORD",
            "crop": str(crop_path),
            "zoom": str(zoom_path) if has_zoom else None,
            "A": a_txt,
            "B": b_txt,
        })
        key_records[item_id] = {
            "page": pid,
            "line_idx": idx,
            "tier": "PLANTED_S1",
            "planted": True,
            "expected": truth,
            "A_src": "TRUTH" if truth == "A" else "CORRUPT",
            "B_src": "TRUTH" if truth == "B" else "CORRUPT",
            "A_text": a_txt,
            "B_text": b_txt,
            "crop": str(crop_path),
            "zoom": str(zoom_path) if has_zoom else None,
            "crop_conf": loc["conf"],
        }

    # Shuffle item ordering within each page so planted items aren't always last, then write items/<pid>.md
    pages_with_items = []
    for p in pages:
        pid = p["id"]
        items = p["_items"]
        if not items:
            continue
        rng.shuffle(items)
        pages_with_items.append(pid)
        md_lines = [f"# Adjudication Items — {pid} ({len(items)} items)\n"]
        for it in items:
            md_lines.append(f"## {it['id']}")
            md_lines.append(f"crop: {it['crop']}")
            if it["zoom"]:
                md_lines.append(f"zoom: {it['zoom']}")
            md_lines.append(f"A: {it['A']}")
            md_lines.append(f"B: {it['B']}")
            md_lines.append("")
        (ITEMS_DIR / f"{pid}.md").write_text("\n".join(md_lines), encoding="utf-8")

    (ADJ_DIR / "key.json").write_text(json.dumps(key_records, indent=2, ensure_ascii=False), encoding="utf-8")
    (ADJ_DIR / "alignment.json").write_text(json.dumps(alignment_dump, indent=2, ensure_ascii=False), encoding="utf-8")
    (ADJ_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "per_page"}, indent=2))
    print(f"Pages needing adjudication ({len(pages_with_items)}): {pages_with_items}")
    for pid, st in summary["per_page"].items():
        print(f"  {pid}: H={st['h_lines']} O={st['o_lines']} tess~={st['tess_body_lines']} disputes={st['disputes']}")


if __name__ == "__main__":
    main()
