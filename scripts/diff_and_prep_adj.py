#!/usr/bin/env python3
"""Diff Pass A vs Pass B transcriptions, run S0 checks, and prep blind crop adjudication items."""

from __future__ import annotations

import csv
import difflib
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("OCR_WORK_DIR", "."))
WORK_TAG = sys.argv[2] if len(sys.argv) > 2 else "dgr"
MANIFEST = BASE / f"manifest/pages_{WORK_TAG}.jsonl"
H_DIR = BASE / f"data/reads/{WORK_TAG}/H"
O_DIR = BASE / f"data/reads/{WORK_TAG}/O"
TESS_DIR = BASE / "data/tess"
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


def load_tess_lines(pid: str) -> List[dict]:
    tsv_path = TESS_DIR / f"{pid}.tsv"
    if not tsv_path.exists():
        return []
    lines_map: Dict[Tuple[int, int, int], List[dict]] = {}
    with open(tsv_path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            txt = (row.get("text") or "").strip()
            if not txt:
                continue
            try:
                key = (int(row["block_num"]), int(row["par_num"]), int(row["line_num"]))
                l, t, w, h = int(row["left"]), int(row["top"]), int(row["width"]), int(row["height"])
                conf = float(row.get("conf", -1))
            except (ValueError, KeyError):
                continue
            lines_map.setdefault(key, []).append({"text": txt, "l": l, "t": t, "r": l + w, "b": t + h, "conf": conf})
    out = []
    for key, words in lines_map.items():
        words.sort(key=lambda x: x["l"])
        l = min(x["l"] for x in words)
        t = min(x["t"] for x in words)
        r = max(x["r"] for x in words)
        b = max(x["b"] for x in words)
        text = " ".join(x["text"] for x in words)
        out.append({"l": l, "t": t, "r": r, "b": b, "cy": (t + b) / 2.0, "text": text, "words": words})
    out.sort(key=lambda x: x["cy"])
    # Drop top running header (y < 145) and bottom quire signature (y > 1830) when estimating body lines
    return out


def locate_line_bbox(
    line_idx: int, total_lines: int, target_text: str, tess_lines: List[dict], img_w: int, img_h: int
) -> Tuple[int, int, int, int, Optional[dict]]:
    """Find best (l, t, r, b) in original page pixels for a target transcription line."""
    clean_target = strip_tags(target_text).lower()
    # Filter tess lines to likely body region (exclude top running header & bottom quire signature)
    body_tess = [tl for tl in tess_lines if tl["cy"] > img_h * 0.06 and tl["cy"] < img_h * 0.92]
    if not body_tess:
        body_tess = tess_lines

    best_score = 0.0
    best_tl = None
    expected_y = img_h * (0.12 + 0.76 * (line_idx / max(1, total_lines - 1)))
    for tl in body_tess:
        sim = difflib.SequenceMatcher(None, clean_target, tl["text"].lower()).ratio()
        # Slight proximity bonus so duplicate short lines (like "a. 750.") pick the right y
        dist_pen = abs(tl["cy"] - expected_y) / img_h
        score = sim - 0.15 * dist_pen
        if score > best_score:
            best_score = score
            best_tl = tl

    if best_tl and best_score >= 0.35:
        return best_tl["l"], best_tl["t"], best_tl["r"], best_tl["b"], best_tl

    # Fallback: proportional y position
    cy = int(expected_y)
    lh = max(36, int((img_h * 0.76) / max(1, total_lines)))
    return int(img_w * 0.08), max(0, cy - lh // 2), int(img_w * 0.92), min(img_h, cy + lh // 2), None


def save_line_crop(
    img: Image.Image, bbox: Tuple[int, int, int, int], out_path: Path, scale: float = 2.5
) -> None:
    w, h = img.size
    _, t, _, b = bbox
    lh = max(34, b - t)
    pad_y = int(lh * 1.4)
    y0 = max(0, t - pad_y)
    y1 = min(h, b + pad_y)
    crop = img.crop((0, y0, w, y1))
    nw, nh = int(round(crop.width * scale)), int(round(crop.height * scale))
    up = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    # Draw red triangles in both margins pointing to exact target line center
    draw = ImageDraw.Draw(up)
    cy_local = int(round(((t + b) / 2.0 - y0) * scale))
    tri = max(14, int(10 * scale))
    draw.polygon([(6, cy_local - tri // 2), (6 + tri, cy_local), (6, cy_local + tri // 2)], fill=(210, 20, 20))
    draw.polygon([(nw - 6, cy_local - tri // 2), (nw - 6 - tri, cy_local), (nw - 6, cy_local + tri // 2)], fill=(210, 20, 20))
    up.save(out_path, format="JPEG", quality=92)


def save_diff_zoom(
    img: Image.Image,
    bbox: Tuple[int, int, int, int],
    a: str,
    b: str,
    out_path: Path,
) -> bool:
    """Save a 4x zoom centered horizontally on the differing character span."""
    sa, sb = strip_tags(a), strip_tags(b)
    if not sa or not sb:
        return False
    # Find first and last differing char index in sa
    sm = difflib.SequenceMatcher(None, sa, sb)
    diff_ranges = [(i1, i2) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
    if not diff_ranges:
        return False
    d0 = diff_ranges[0][0]
    d1 = diff_ranges[-1][1]
    frac0 = max(0.0, (d0 - 6) / max(1, len(sa)))
    frac1 = min(1.0, (d1 + 6) / max(1, len(sa)))
    if frac1 - frac0 > 0.65:
        return False  # Whole-line difference; full-width crop is better

    w, h = img.size
    l, t, r, bot = bbox
    span_w = max(100, r - l)
    x0 = max(0, int(l + span_w * frac0) - 40)
    x1 = min(w, int(l + span_w * frac1) + 40)
    lh = max(34, bot - t)
    y0 = max(0, t - int(lh * 0.7))
    y1 = min(h, bot + int(lh * 0.7))
    crop = img.crop((x0, y0, x1, y1))
    up = crop.resize((crop.width * 4, crop.height * 4), Image.Resampling.LANCZOS)
    up.save(out_path, format="JPEG", quality=93)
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
        "per_page": {},
    }
    key_records = {}
    alignment_dump = {}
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

        tess_lines = load_tess_lines(pid)
        img = Image.open(p["path"])
        img_w, img_h = img.size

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

                ref_txt = o_txt or h_txt
                l, t, r, b, _ = locate_line_bbox(idx, len(aligned), ref_txt, tess_lines, img_w, img_h)
                crop_path = CROPS_DIR / f"{item_id}.jpg"
                save_line_crop(img, (l, t, r, b), crop_path)

                zoom_path = CROPS_DIR / f"{item_id}_zoom.jpg"
                has_zoom = False
                if h_txt and o_txt:
                    has_zoom = save_diff_zoom(img, (l, t, r, b), h_txt, o_txt, zoom_path)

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
        tess_lines = load_tess_lines(pid)
        l, t, r, b, _ = locate_line_bbox(idx, total_lines, good_txt, tess_lines, img.width, img.height)
        item_num = len(p["_items"]) + 1
        item_id = f"{pid}-{item_num:02d}"
        crop_path = CROPS_DIR / f"{item_id}.jpg"
        save_line_crop(img, (l, t, r, b), crop_path)
        zoom_path = CROPS_DIR / f"{item_id}_zoom.jpg"
        has_zoom = save_diff_zoom(img, (l, t, r, b), good_txt, bad_txt, zoom_path)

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
