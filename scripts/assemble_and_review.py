#!/usr/bin/env python3
"""Assemble adjudicated transcription, run Morceus OOV audit, emit Morcus JSON + interactive review HTML."""

from __future__ import annotations

import base64
import difflib
import html
import json
import os
import random
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("OCR_WORK_DIR", "."))
WORK_TAG = sys.argv[2] if len(sys.argv) > 2 else "work"
REVIEW_OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else (BASE / f"{WORK_TAG}_review.html")

MANIFEST = BASE / f"manifest/pages_{WORK_TAG}.jsonl"
ADJ_DIR = BASE / f"data/adj/{WORK_TAG}"
ANS_DIR = ADJ_DIR / "answers"
FINAL_DIR = BASE / f"data/final/{WORK_TAG}"
RESULTS_DIR = BASE / "results"

TAG_RE = re.compile(r"<m>[^<]*</m>\s*|</?(?:head|v|i|gr|sic(?:\s+corr=\"[^\"]*\")?)>|<(?:ch\s+n=\"\d+\"|p|gap\s+reason=\"[^\"]*\")/>")


def strip_tags(s: str) -> str:
    return TAG_RE.sub("", s)


def norm_cosmetic(s: str) -> str:
    t = re.sub(r"\s+([,.;:?!])", r"\1", s)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def b64_img(path: str) -> str:
    data = Path(path).read_bytes()
    ext = Path(path).suffix.lower().lstrip(".")
    mime = "image/png" if ext == "png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def load_answers() -> Dict[str, str]:
    ans: Dict[str, str] = {}
    if not ANS_DIR.exists():
        return ans
    for p in sorted(ANS_DIR.glob("*.txt")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split("\t", 1)
            if len(parts) == 2:
                ans[parts[0].strip()] = parts[1].strip()
    return ans


def resolve_sic(s: str) -> str:
    return re.sub(r'<sic\s+corr="([^"]*)">[^<]*</sic>', r"\1", s)


def join_hyphenated_lines(lines: List[str]) -> str:
    """Join diplomatic lines into clean prose paragraphs, de-hyphenating line breaks (even inside <i>/<gr>)."""
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        # Check if previous line ended with a hyphen, possibly closed by </i> or </gr>
        m_end = re.search(r"-(</(?:i|gr)>)?$", out)
        if m_end and not out.endswith("--") and not out.endswith("—"):
            close_tag = m_end.group(1) or ""
            # Strip trailing hyphen (and its closing tag if next line reopens the same tag)
            if close_tag:
                open_tag = close_tag.replace("</", "<")
                if ln.startswith(open_tag):
                    out = out[: m_end.start()] + ln[len(open_tag) :]
                else:
                    out = out[: m_end.start()] + close_tag + ln
            else:
                out = out[: m_end.start()] + ln
        elif out:
            out += " " + ln
        else:
            out = ln
    # Merge adjacent </i> <i> and </gr> <gr> across joined lines
    out = re.sub(r"</i>\s+<i>", " ", out)
    out = re.sub(r"</gr>\s+<gr>", " ", out)
    return out


def render_inline_diff_html(a: str, b: str) -> Tuple[str, str]:
    sm = difflib.SequenceMatcher(None, a, b)
    ha, hb = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        sa, sb = html.escape(a[i1:i2]), html.escape(b[j1:j2])
        if tag == "equal":
            ha.append(sa)
            hb.append(sb)
        elif tag == "replace":
            ha.append(f'<mark class="diff-a">{sa}</mark>')
            hb.append(f'<mark class="diff-b">{sb}</mark>')
        elif tag == "delete":
            ha.append(f'<mark class="diff-a">{sa}</mark>')
        elif tag == "insert":
            hb.append(f'<mark class="diff-b">{sb}</mark>')
    return "".join(ha), "".join(hb)


def run_morceus_oov_check(latin_text: str) -> dict:
    """Run read-only Morceus analysis via morcus-net's native morceus_rust Cruncher."""
    no_gr = re.sub(r"<gr>.*?</gr>", " ", latin_text)
    plain = strip_tags(resolve_sic(no_gr))
    tokens = re.findall(r"[A-Za-zÀ-ÿ]+", plain)
    unique_tokens = sorted(set(tokens))

    morcus_root = os.environ.get("MORCUS_NET_DIR", "../morcus-net")
    node_code = f"""
const fs = require('fs');
const path = require('path');
const morcusRoot = {json.dumps(morcus_root)};
const {{ Cruncher }} = require(path.join(morcusRoot, 'build/corpus-rust-bindings'));
const c = new Cruncher(path.join(morcusRoot, 'build/morceus/processed/morceusTables.json'));
const tokens = JSON.parse(fs.readFileSync(0, 'utf8'));
const oov = [];
for (const tok of tokens) {{
  let r = JSON.parse(c.crunch(tok, false, false));
  if (!r.length) r = JSON.parse(c.crunch(tok.toLowerCase(), false, false));
  if (!r.length) oov.push(tok);
}}
console.log(JSON.stringify({{ total_unique: tokens.length, oov_count: oov.length, oov }}));
"""
    try:
        proc = subprocess.run(
            ["node", "-e", node_code],
            input=json.dumps(unique_tokens),
            text=True,
            capture_output=True,
            timeout=30,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            res = json.loads(proc.stdout.strip().splitlines()[-1])
            res["total_tokens"] = len(tokens)
            return res
        return {"total_tokens": len(tokens), "total_unique": len(unique_tokens), "error": proc.stderr[-400:]}
    except Exception as exc:
        return {"total_tokens": len(tokens), "total_unique": len(unique_tokens), "error": str(exc)}


def assemble_dgr_json(final_lines_by_page: Dict[str, List[str]], pages: List[dict]) -> dict:
    """Assemble structured Morcus-compatible JSON for Suetonius De Grammaticis et Rhetoribus."""
    # Separate:
    # - De Grammaticis (ch 1..24, p257..p267)
    # - De Rhetoribus extant (ch 1..6, p268..p271)
    # - Roth's editorial appendix (p272: Reliqua desiderantur + index 7..17 + Jerome Chronicon)
    section = "grammatici"
    cur_ch = None
    cur_block_type = "prose"  # prose or verse
    cur_lines: List[str] = []
    # Map (section, ch) -> list of blocks (each block = {"type": "prose"|"verse", "text": str})
    chapters: Dict[Tuple[str, str], List[dict]] = {}
    appendix_blocks: List[dict] = []

    def flush_block():
        nonlocal cur_lines, cur_block_type
        if not cur_lines:
            return
        if cur_block_type == "verse":
            text = "\n".join(re.sub(r"</?v>", "", ln).strip() for ln in cur_lines)
        else:
            text = join_hyphenated_lines(cur_lines)
        if section == "appendix":
            appendix_blocks.append({"ch": cur_ch, "type": cur_block_type, "text": text})
        elif cur_ch is not None:
            chapters.setdefault((section, cur_ch), []).append({"type": cur_block_type, "text": text})
        cur_lines = []

    for p in pages:
        pid = p["id"]
        if p["page"] == 272:
            flush_block()
            section = "appendix"
            cur_ch = "intro"
        for raw_ln in final_lines_by_page[pid]:
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith("<head>"):
                flush_block()
                if "RHETOR" in ln.upper():
                    section = "rhetores"
                else:
                    section = "grammatici"
                continue
            m_ch = re.match(r'^<ch\s+n="(\d+)"/>(.*)$', ln)
            if m_ch:
                ch_num = m_ch.group(1)
                rest = m_ch.group(2).strip()
                # Roth 1858 p. 258 prints marginal `3` on L5 (`Ro. ... Aelius`), mid-sentence after
                # L3's indented `<p/>Instruxerunt auxeruntque...` (where standard Suetonius Gramm. 3 begins).
                # Move the already-started `Instruxerunt...` paragraph into Gramm. 3 rather than splitting `eques Ro.`.
                if section == "grammatici" and ch_num == "3" and cur_lines and cur_lines[0].startswith("Instruxerunt"):
                    cur_ch = ch_num
                    cur_lines.append(rest)
                else:
                    flush_block()
                    cur_ch = ch_num
                    cur_block_type = "prose"
                    cur_lines = [rest]
                continue
            if ln.startswith("<p/>"):
                flush_block()
                cur_block_type = "prose"
                cur_lines = [ln[4:].strip()]
                continue
            if ln.startswith("<v>"):
                if cur_block_type != "verse":
                    flush_block()
                    cur_block_type = "verse"
                cur_lines.append(ln)
                continue
            # Regular continuation line
            if cur_block_type == "verse":
                flush_block()
                cur_block_type = "prose"
            cur_lines.append(ln)
    flush_block()

    rows = []
    # De Grammaticis 1..24
    for (sec, ch), blocks in chapters.items():
        sec_label = "Gramm" if sec == "grammatici" else "Rhet"
        # Render plain Morcus row text (preserving verse linebreaks & paragraph breaks)
        parts = []
        for b in blocks:
            txt = resolve_sic(b["text"])
            # Strip <i>/<gr> tags for plain Morcus row text; keep diplomatic markup in rich_blocks
            parts.append(strip_tags(txt))
        rows.append([[sec_label, ch], "\n\n".join(parts)])

    return {
        "workId": "suetonius-de-grammaticis-et-rhetoribus-roth1858",
        "phiId": "LAT1348.004",
        "author": "C. Suetonius Tranquillus",
        "title": "De Grammaticis et Rhetoribus",
        "edition": {
            "editor": "Carolus Ludovicus Roth",
            "title": "C. Suetoni Tranquilli quae supersunt omnia",
            "publisher": "B. G. Teubner (Leipzig)",
            "year": 1858,
            "publicDomain": True,
            "source": "Bayerische Staatsbibliothek / MDZ (bsb10246629, URN urn:nbn:de:bvb:12-bsb10246629-2)",
            "pages": "257-272",
        },
        "textParts": ["section", "chapter"],
        "rows": rows,
        "richChapters": [
            {"section": sec, "chapter": ch, "blocks": blocks}
            for (sec, ch), blocks in chapters.items()
        ],
        "editorialAppendix_p272": {
            "note": "Roth's p. 272 appendix (index praemissus names 7-17 + Jerome Chronicon testimonia + Scholia ad Iuvenal. 3, 74) — isolated from extant Suetonian prose.",
            "blocks": appendix_blocks,
        },
    }


def main() -> None:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    pages = [json.loads(ln) for ln in MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    alignment = json.loads((ADJ_DIR / "alignment.json").read_text(encoding="utf-8"))
    key_records = json.loads((ADJ_DIR / "key.json").read_text(encoding="utf-8"))
    answers = load_answers()

    # Check planted S1 accuracy
    planted_total = 0
    planted_right = 0
    planted_unsure = 0
    planted_wrong = 0
    planted_details = []
    for iid, kr in sorted(key_records.items()):
        if not kr.get("planted"):
            continue
        planted_total += 1
        ans = answers.get(iid, "MISSING")
        exp = kr["expected"]
        if ans == exp:
            planted_right += 1
            verdict = "RIGHT"
        elif ans == "UNSURE":
            planted_unsure += 1
            verdict = "UNSURE"
        else:
            planted_wrong += 1
            verdict = "WRONG"
        planted_details.append({"id": iid, "page": kr["page"], "expected": exp, "answer": ans, "verdict": verdict})

    # Assemble final lines per page + collect review cards
    provenance_rows = []
    final_lines_by_page: Dict[str, List[str]] = {}
    review_cards = []
    agreed_by_page: Dict[str, List[Tuple[str, int, int, str, str]]] = {}
    agreed_fallback_by_page: Dict[str, List[Tuple[str, int, int, str, str]]] = {}

    counts = {
        "total_lines": 0,
        "agreed": 0,
        "s4_auto": 0,
        "adj_A": 0,
        "adj_B": 0,
        "adj_OWN": 0,
        "adj_UNSURE": 0,
        "adj_MISSING": 0,
        "picked_H": 0,
        "picked_O": 0,
    }

    for p in pages:
        pid = p["id"]
        recs = alignment[pid]
        page_final: List[str] = []
        for rec in recs:
            counts["total_lines"] += 1
            tier = rec["tier"]
            h_txt, o_txt = rec["h"], rec["o"]
            if tier == "AGREE":
                counts["agreed"] += 1
                chosen = h_txt
                src = "AGREE"
                if "<head>" not in chosen and strip_tags(chosen).strip():
                    item = (pid, rec["line_idx"], len(recs), chosen, p["path"])
                    if len(strip_tags(chosen)) > 25:
                        agreed_by_page.setdefault(pid, []).append(item)
                    else:
                        agreed_fallback_by_page.setdefault(pid, []).append(item)
            elif tier == "S4_COSMETIC":
                counts["s4_auto"] += 1
                chosen = norm_cosmetic(o_txt)
                src = "S4_AUTO_O"
            else:
                iid = rec["item_id"]
                kr = key_records[iid]
                ans = answers.get(iid, "MISSING")
                if ans == "A":
                    counts["adj_A"] += 1
                    chosen = kr["A_text"]
                    src = f"ADJ_{kr['A_src']}"
                    counts[f"picked_{kr['A_src']}"] += 1
                elif ans == "B":
                    counts["adj_B"] += 1
                    chosen = kr["B_text"]
                    src = f"ADJ_{kr['B_src']}"
                    counts[f"picked_{kr['B_src']}"] += 1
                elif ans.startswith("OWN "):
                    counts["adj_OWN"] += 1
                    chosen = ans[4:].strip()
                    src = "ADJ_OWN"
                elif ans == "UNSURE":
                    counts["adj_UNSURE"] += 1
                    chosen = o_txt or h_txt
                    src = "UNSURE_FALLBACK_O"
                else:
                    counts["adj_MISSING"] += 1
                    chosen = o_txt or h_txt
                    src = "MISSING_FALLBACK_O"

                # Add ALL real disputes to the review page (priority sorted: UNSURE/S0/OWN first, then S1, S2, S3)
                review_cards.append({
                    "id": iid,
                    "kind": "dispute",
                    "page": pid,
                    "line_idx": rec["line_idx"] + 1,
                    "tier": tier,
                    "H": h_txt,
                    "O": o_txt,
                    "adj_raw": ans,
                    "chosen": chosen,
                    "chosen_src": src,
                    "crop": kr["crop"],
                    "zoom": kr.get("zoom"),
                    "crop_conf": kr.get("crop_conf"),
                })

            if chosen:
                page_final.append(chosen)
            prov_row = {
                "page": pid,
                "line_idx": rec["line_idx"] + 1,
                "tier": tier,
                "source": src,
                "final": chosen,
            }
            if tier != "AGREE":
                prov_row["H"] = h_txt
                prov_row["O"] = o_txt
            provenance_rows.append(prov_row)

        final_lines_by_page[pid] = page_final
        (FINAL_DIR / f"{pid}.txt").write_text("\n".join(page_final) + "\n", encoding="utf-8")

    (FINAL_DIR / "provenance.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in provenance_rows) + "\n",
        encoding="utf-8",
    )

    # Page-stratified agreed-line sample: max(25, 1 line per page) with 2.5x crops for shared-error QA
    from diff_and_prep_adj import locate_page, save_line_crop
    rng = random.Random(2026112901)
    page_order = {p["id"]: i for i, p in enumerate(pages)}
    selected_agreed: List[Tuple[str, int, int, str, str]] = []
    selected_keys = set()
    remaining_pool: List[Tuple[str, int, int, str, str]] = []
    for p in pages:
        pid = p["id"]
        cands = list(agreed_by_page.get(pid, []))
        if not cands:
            cands = list(agreed_fallback_by_page.get(pid, []))
        if cands:
            pick = rng.choice(cands)
            selected_agreed.append(pick)
            selected_keys.add((pick[0], pick[1]))
            for item in agreed_by_page.get(pid, []):
                if (item[0], item[1]) not in selected_keys:
                    remaining_pool.append(item)
    target_qa = max(25, len(selected_agreed))
    if len(selected_agreed) < target_qa and remaining_pool:
        rng.shuffle(remaining_pool)
        need = target_qa - len(selected_agreed)
        selected_agreed.extend(remaining_pool[:need])
    selected_agreed.sort(key=lambda x: (page_order.get(x[0], 999999), x[1]))

    agreed_sample_dir = ADJ_DIR / "agreed_crops"
    agreed_sample_dir.mkdir(parents=True, exist_ok=True)
    agreed_cards = []
    page_locs: Dict[str, List[dict]] = {}
    page_imgs: Dict[str, Image.Image] = {}
    for k, (pid, lidx, total_l, txt, img_path) in enumerate(selected_agreed, 1):
        if pid not in page_imgs:
            page_imgs = {pid: Image.open(img_path)}  # samples are page-ordered: keep one page open
            page_imgs[pid].load()
            page_locs[pid] = locate_page(pid, [rec["o"] or rec["h"] for rec in alignment[pid]], page_imgs[pid])
        img = page_imgs[pid]
        loc = page_locs[pid][lidx]
        cpath = agreed_sample_dir / f"agreed_{k:02d}_{pid}_L{lidx+1:02d}.jpg"
        save_line_crop(img, loc["box"], cpath)
        agreed_cards.append({
            "id": f"AGREED-{k:02d}",
            "kind": "agreed_qa",
            "page": pid,
            "line_idx": lidx + 1,
            "tier": "AGREED_SAMPLE",
            "H": txt,
            "O": txt,
            "adj_raw": "AGREED",
            "chosen": txt,
            "chosen_src": "AGREE",
            "crop": str(cpath),
            "zoom": None,
            "crop_conf": loc["conf"],
        })

    # Run Morceus OOV check on full assembled text (join across page breaks too!)
    all_flat_lines = [ln for p in pages for ln in final_lines_by_page[p["id"]] if not ln.startswith("<head>")]
    all_joined = join_hyphenated_lines([re.sub(r'^(?:<ch\s+n="\d+"/>|<p/>|<v>)|</v>$', "", ln) for ln in all_flat_lines])
    oov_report = run_morceus_oov_check(all_joined)

    # Assemble structured JSON if DGR
    work_json = None
    if WORK_TAG == "dgr":
        work_json = assemble_dgr_json(final_lines_by_page, pages)
        (RESULTS_DIR / "suetonius_de_grammaticis_et_rhetoribus.json").write_text(
            json.dumps(work_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # Sort dispute cards by priority
    tier_prio = {"S0_STRUCTURAL": 0, "S1_WORD": 1, "S2_MAJOR": 2, "S3_MINOR": 3}
    review_cards.sort(key=lambda c: (0 if "UNSURE" in c["adj_raw"] or c["adj_raw"].startswith("OWN ") else 1, tier_prio.get(c["tier"], 9), c["page"], c["line_idx"]))

    # Embed base64 images for standalone review HTML
    all_cards_payload = []
    for card in review_cards + agreed_cards:
        ha, hb = render_inline_diff_html(card["H"], card["O"])
        all_cards_payload.append({
            "id": card["id"],
            "kind": card["kind"],
            "page": card["page"],
            "line": card["line_idx"],
            "tier": card["tier"],
            "H": card["H"],
            "O": card["O"],
            "H_diff": ha,
            "O_diff": hb,
            "adj_raw": card["adj_raw"],
            "chosen": card["chosen"],
            "chosen_src": card["chosen_src"],
            "crop_b64": b64_img(card["crop"]),
            "zoom_b64": b64_img(card["zoom"]) if card.get("zoom") and Path(card["zoom"]).exists() else None,
        })
        # Optional locator confidence ("high" / "medium" / "low"); absent for older key.json files.
        if card.get("crop_conf"):
            all_cards_payload[-1]["crop_conf"] = card["crop_conf"]

    agree_pct = 100.0 * counts["agreed"] / max(1, counts["total_lines"])
    oov_str = f"{oov_report.get('oov_count', '?')} / {oov_report.get('total_unique', '?')} unique"
    oov_list_html = ", ".join(f"<code>{html.escape(w)}</code>" for w in oov_report.get("oov", [])) or "<em>None</em>"

    # Build self-contained interactive review HTML
    payload_json = json.dumps(all_cards_payload).replace("</", "<\\/")
    title_str = sys.argv[4] if len(sys.argv) > 4 else f"{WORK_TAG} — Human Review &amp; QA"
    source_label = sys.argv[5] if len(sys.argv) > 5 else "Blind Dual-Pass VLM OCR → Crop Adjudication"
    export_slug = sys.argv[6] if len(sys.argv) > 6 else WORK_TAG
    page_base = ""
    if pages:
        p0 = Path(pages[0]["path"])
        for parent in p0.parents:
            if parent.name == "pages" and parent.parent.name == "data":
                run_name = parent.parent.parent.name
                if re.fullmatch(r"[a-z0-9_-]+", run_name):
                    rel = p0.parent.relative_to(parent).as_posix()
                    if rel == ".":
                        page_base = f"/pages/{run_name}/"
                    elif re.fullmatch(r"[a-z0-9_]+", rel):
                        page_base = f"/pages/{run_name}/{rel}/"
                break

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title_str}</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    :root {{
      --rv-bg: var(--background, #f8fafc);
      --rv-fg: var(--foreground, #0f172a);
      --rv-card: var(--card, #ffffff);
      --rv-border: var(--border, #cbd5e1);
      --rv-muted: var(--muted-foreground, #64748b);
      --rv-primary: var(--primary, #2563eb);
      --rv-primary-fg: var(--primary-foreground, #ffffff);
      --rv-success: var(--success, #16a34a);
      --rv-error: var(--error, #dc2626);
      --rv-warn: #d97706;
      --rv-indigo: #4f46e5;
      --rv-custom: #7c3aed;
      --rv-badcrop: #e11d48;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --rv-bg: var(--background, #0f1117);
        --rv-fg: var(--foreground, #e6e9f2);
        --rv-card: var(--card, #171a23);
        --rv-border: var(--border, #2b3142);
        --rv-muted: var(--muted-foreground, #98a2b3);
        --rv-primary: var(--primary, #3b82f6);
        --rv-primary-fg: var(--primary-foreground, #ffffff);
        --rv-success: var(--success, #22c55e);
        --rv-error: var(--error, #ef4444);
        --rv-warn: #f59e0b;
        --rv-indigo: #6366f1;
        --rv-custom: #a78bfa;
        --rv-badcrop: #f43f5e;
      }}
    }}
    body {{ background: var(--rv-bg); color: var(--rv-fg); }}
    mark.diff-a {{ background: color-mix(in srgb, var(--rv-error) 28%, transparent); color: inherit; border-radius: 3px; padding: 0 2px; }}
    mark.diff-b {{ background: color-mix(in srgb, var(--rv-success) 28%, transparent); color: inherit; border-radius: 3px; padding: 0 2px; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
    button {{ cursor: pointer; }}
    #filters button {{
      transition: background-color 120ms ease, color 120ms ease, border-color 120ms ease;
    }}
    #filters button.filter-active {{
      background: var(--rv-primary) !important;
      color: var(--rv-primary-fg) !important;
      border-color: var(--rv-primary) !important;
      font-weight: 600;
    }}
    .review-card {{
      border-left-width: 4px;
      border-left-style: solid;
      border-left-color: transparent;
      transition: border-color 150ms ease, box-shadow 150ms ease;
    }}
    .review-card.focused {{
      box-shadow: 0 0 0 2px color-mix(in srgb, var(--rv-primary) 55%, transparent);
    }}
    .review-card[data-status="ACCEPT"] {{ border-left-color: var(--rv-success); }}
    .review-card[data-status="H"] {{ border-left-color: var(--rv-primary); }}
    .review-card[data-status="O"] {{ border-left-color: var(--rv-indigo); }}
    .review-card[data-status="FLAG"] {{ border-left-color: var(--rv-warn); }}
    .review-card[data-status="BAD_CROP"] {{ border-left-color: var(--rv-badcrop); }}
    .review-card[data-status="CUSTOM"] {{ border-left-color: var(--rv-custom); }}

    .card-btn {{
      transition: background-color 120ms ease, color 120ms ease, border-color 120ms ease, transform 80ms ease;
    }}
    .card-btn:hover {{
      background: color-mix(in srgb, var(--rv-primary) 12%, transparent);
    }}
    .card-btn:active {{
      transform: scale(0.98);
    }}
    .card-btn.active {{
      font-weight: 600;
      color: #ffffff !important;
      border-color: transparent !important;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.22);
    }}
    .card-btn.active[data-act="ACCEPT"] {{ background: var(--rv-success) !important; }}
    .card-btn.active[data-act="H"] {{ background: var(--rv-primary) !important; }}
    .card-btn.active[data-act="O"] {{ background: var(--rv-indigo) !important; }}
    .card-btn.active[data-act="FLAG"] {{ background: var(--rv-warn) !important; }}
    .card-btn.active[data-act="BAD_CROP"] {{ background: var(--rv-badcrop) !important; }}

    .status-pill {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      border: 1px solid var(--rv-border);
      color: var(--rv-muted);
      background: transparent;
    }}
    .status-pill[data-status="ACCEPT"] {{
      color: #ffffff; background: var(--rv-success); border-color: var(--rv-success);
    }}
    .status-pill[data-status="H"] {{
      color: #ffffff; background: var(--rv-primary); border-color: var(--rv-primary);
    }}
    .status-pill[data-status="O"] {{
      color: #ffffff; background: var(--rv-indigo); border-color: var(--rv-indigo);
    }}
    .status-pill[data-status="FLAG"] {{
      color: #ffffff; background: var(--rv-warn); border-color: var(--rv-warn);
    }}
    .status-pill[data-status="BAD_CROP"] {{
      color: #ffffff; background: var(--rv-badcrop); border-color: var(--rv-badcrop);
    }}
    .status-pill[data-status="CUSTOM"] {{
      color: #ffffff; background: var(--rv-custom); border-color: var(--rv-custom);
    }}
    .saved-flash {{
      font-size: 11px;
      font-weight: 600;
      color: var(--rv-success);
      opacity: 0;
      transition: opacity 200ms ease;
      pointer-events: none;
    }}
    .saved-flash.show {{ opacity: 1; }}
    .clear-btn {{
      font-size: 11px;
      color: var(--rv-muted);
      padding: 2px 6px;
      border-radius: 4px;
      border: 1px solid var(--rv-border);
    }}
    .clear-btn:hover {{
      color: var(--rv-error);
      border-color: var(--rv-error);
    }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0">
  <div class="max-w-5xl mx-auto px-6 py-6 space-y-6">
    <header class="border-b border-[var(--border)] pb-4 space-y-3">
      <div class="flex flex-wrap items-baseline justify-between gap-2">
        <h1 class="text-xl font-semibold tracking-tight">{title_str}</h1>
        <span class="text-xs text-[var(--muted-foreground)] mono">{html.escape(source_label)}</span>
      </div>
      <div class="grid grid-cols-2 sm:grid-cols-5 gap-3">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2">
          <div class="text-xs text-[var(--muted-foreground)]">Pages / Lines</div>
          <div class="text-sm font-semibold mono mt-0.5">{len(pages)} pp · {counts['total_lines']} lines</div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2">
          <div class="text-xs text-[var(--muted-foreground)]">Exact Pass A/B Agree</div>
          <div class="text-sm font-semibold mono mt-0.5 text-[var(--success)]">{counts['agreed']} / {counts['total_lines']} ({agree_pct:.1f}%)</div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2">
          <div class="text-xs text-[var(--muted-foreground)]">Disputes / Unsure</div>
          <div class="text-sm font-semibold mono mt-0.5">{len(review_cards)} total · {counts['adj_UNSURE']} unsure</div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2">
          <div class="text-xs text-[var(--muted-foreground)]">Planted S1 QA</div>
          <div class="text-sm font-semibold mono mt-0.5 text-[var(--success)]">{planted_right} / {planted_total} right ({planted_wrong} wrong)</div>
        </div>
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2">
          <div class="text-xs text-[var(--muted-foreground)]">Morceus OOV</div>
          <div class="text-sm font-semibold mono mt-0.5">{oov_str}</div>
        </div>
      </div>
      <div class="text-xs text-[var(--muted-foreground)] bg-[var(--card)] border border-[var(--border)] rounded-lg px-3 py-2 space-y-1">
        <div><strong class="text-[var(--foreground)]">Adjudicator picks:</strong> Pass A={counts['picked_H']}, Pass B={counts['picked_O']}, Own={counts['adj_OWN']}, Unsure={counts['adj_UNSURE']}, Auto-S4={counts['s4_auto']}. Use filters below or keys <code>1</code> (Accept Adjudicated), <code>2</code> (Pick Pass A), <code>3</code> (Pick Pass B), <code>u</code> (Flag/Unsure), <code>c</code> (Bad crop), <code>j</code>/<code>n</code>/<code>→</code> (Next), <code>k</code>/<code>p</code>/<code>←</code> (Prev), then Export JSON.</div>
        <div><strong class="text-[var(--foreground)]">Morceus OOV tokens ({oov_report.get('oov_count', '?')}, mostly proper names &amp; rare technical/archaic Latin):</strong> {oov_list_html}</div>
      </div>
    </header>

    <div class="flex flex-wrap items-center justify-between gap-2">
      <div class="flex flex-wrap gap-2 text-xs" id="filters">
        <button data-filter="all" class="px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)] font-medium">All ({len(review_cards) + len(agreed_cards)})</button>
        <button data-filter="dispute" class="px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)]">Disputes ({len(review_cards)})</button>
        <button data-filter="priority" class="px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)]">S0/S1/Unsure/Own</button>
        <button data-filter="agreed_qa" class="px-3 py-1.5 rounded border border-[var(--border)] bg-[var(--card)]">Agreed QA Sample ({len(agreed_cards)})</button>
      </div>
      <div class="flex items-center gap-2 text-xs">
        <span id="progress" class="mono text-[var(--muted-foreground)]"></span>
        <button id="exportBtn" class="px-3 py-1.5 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-medium">Export Review JSON</button>
      </div>
    </div>

    <main id="cards" class="space-y-4"></main>
  </div>

  <script>
    const CARDS = {payload_json};
    // Populate standalone browser fallbacks if host theme CSS variables are absent
    (function ensureThemeVars() {{
      const rootStyle = getComputedStyle(document.documentElement);
      if (rootStyle.getPropertyValue("--background").trim()) return;
      const apply = () => {{
        const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
        const vars = dark ? {{
          "--background": "#0f1117",
          "--foreground": "#e6e9f2",
          "--card": "#171a23",
          "--border": "#2b3142",
          "--muted-foreground": "#98a2b3",
          "--primary": "#3b82f6",
          "--primary-foreground": "#ffffff",
          "--success": "#22c55e",
          "--error": "#ef4444"
        }} : {{
          "--background": "#f8fafc",
          "--foreground": "#0f172a",
          "--card": "#ffffff",
          "--border": "#cbd5e1",
          "--muted-foreground": "#64748b",
          "--primary": "#2563eb",
          "--primary-foreground": "#ffffff",
          "--success": "#16a34a",
          "--error": "#dc2626"
        }};
        for (const [k, v] of Object.entries(vars)) {{
          document.documentElement.style.setProperty(k, v);
        }}
      }};
      apply();
      window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", apply);
    }})();

    const STORAGE_KEY = "morcus_ocr_{export_slug}_review_v2";
    const PAGE_BASE = "{page_base}";
    let answers = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
    const hasDisputes = CARDS.some(c => c.kind === "dispute");
    let currentFilter = hasDisputes ? "dispute" : "agreed_qa";
    let focusedIdx = 0;

    const BTN_LABELS = {{
      ACCEPT: "1: Accept Final",
      H: "2: Use H",
      O: "3: Use O",
      FLAG: "u: Flag / Unsure",
      BAD_CROP: "c: Bad crop",
    }};

    function statusMeta(ans) {{
      if (!ans || !ans.action) return {{ status: "", label: "Unreviewed" }};
      switch (ans.action) {{
        case "ACCEPT": return {{ status: "ACCEPT", label: "✓ Accepted Final" }};
        case "H": return {{ status: "H", label: "✓ Selected Pass A (H)" }};
        case "O": return {{ status: "O", label: "✓ Selected Pass B (O)" }};
        case "FLAG": return {{ status: "FLAG", label: "⚑ Flagged / Unsure" }};
        case "BAD_CROP": return {{ status: "BAD_CROP", label: "✂ Bad Crop" }};
        case "CUSTOM": return {{ status: "CUSTOM", label: "✎ Custom Override Saved" }};
        default: return {{ status: ans.action, label: "✓ " + ans.action }};
      }}
    }}

    function save() {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(answers));
      updateProgress();
    }}

    function updateProgress() {{
      const done = Object.keys(answers).length;
      const el = document.getElementById("progress");
      el.textContent = `Reviewed: ${{done}} / ${{CARDS.length}}`;
      el.style.color = done > 0 ? "var(--rv-success)" : "";
      el.style.fontWeight = done > 0 ? "600" : "";
    }}

    function updateFilterButtons() {{
      document.querySelectorAll("#filters button").forEach(btn => {{
        btn.classList.toggle("filter-active", btn.dataset.filter === currentFilter);
      }});
    }}

    function filteredCards() {{
      return CARDS.filter(c => {{
        if (currentFilter === "all") return true;
        if (currentFilter === "dispute") return c.kind === "dispute";
        if (currentFilter === "agreed_qa") return c.kind === "agreed_qa";
        if (currentFilter === "priority") return c.kind === "dispute" && (c.tier === "S0_STRUCTURAL" || c.tier === "S1_WORD" || c.adj_raw === "UNSURE" || c.adj_raw.startsWith("OWN "));
        return true;
      }});
    }}

    function syncCardUI(el, cardId, flashSaved) {{
      const ans = answers[cardId] || null;
      const meta = statusMeta(ans);
      el.dataset.status = meta.status;
      const pill = el.querySelector(".status-pill");
      if (pill) {{
        pill.dataset.status = meta.status;
        pill.textContent = meta.label;
      }}
      el.querySelectorAll("button[data-act]").forEach(btn => {{
        const act = btn.dataset.act;
        const isActive = ans?.action === act;
        btn.classList.toggle("active", isActive);
        btn.setAttribute("aria-pressed", isActive ? "true" : "false");
        const prefix = isActive ? (act === "FLAG" ? "⚑ " : act === "BAD_CROP" ? "✂ " : "✓ ") : "";
        btn.textContent = prefix + (BTN_LABELS[act] || act);
      }});
      const clearBtn = el.querySelector(".clear-btn");
      if (clearBtn) {{
        clearBtn.style.display = ans ? "inline-flex" : "none";
      }}
      if (flashSaved) {{
        const flash = el.querySelector(".saved-flash");
        if (flash) {{
          flash.textContent = ans ? "Saved ✓" : "Cleared";
          flash.classList.add("show");
          clearTimeout(flash._t);
          flash._t = setTimeout(() => flash.classList.remove("show"), 1400);
        }}
      }}
    }}

    function setFocused(idx, shouldScroll) {{
      const cards = document.querySelectorAll("#cards article.review-card");
      if (!cards.length) return;
      focusedIdx = Math.max(0, Math.min(idx, cards.length - 1));
      cards.forEach((node, i) => node.classList.toggle("focused", i === focusedIdx));
      if (shouldScroll) {{
        cards[focusedIdx].scrollIntoView({{ behavior: "smooth", block: "center" }});
      }}
    }}

    function render() {{
      updateFilterButtons();
      const root = document.getElementById("cards");
      root.innerHTML = "";
      const list = filteredCards();
      if (!list.length) {{
        root.innerHTML = `<div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-6 text-sm text-[var(--muted-foreground)]">No cards match this filter. Try switching tabs above.</div>`;
        updateProgress();
        return;
      }}
      list.forEach((c, idx) => {{
        const ans = answers[c.id] || null;
        const el = document.createElement("article");
        el.id = "card-" + c.id;
        el.dataset.cardId = c.id;
        el.dataset.idx = String(idx);
        el.className = "review-card bg-[var(--card)] border border-[var(--border)] rounded-lg p-4 space-y-3";
        const badgeColor = c.tier === "S0_STRUCTURAL" ? "text-[var(--error)]" : c.tier === "S1_WORD" ? "text-amber-500" : "text-[var(--muted-foreground)]";
        el.innerHTML = `
          <div class="flex flex-wrap items-center justify-between gap-2 text-xs mono">
            <div class="flex flex-wrap items-center gap-2">
              <span class="font-semibold">${{c.id}}</span>
              <span class="text-[var(--muted-foreground)]">${{c.page}} L${{c.line}}</span>
              ${{PAGE_BASE ? `<a href="${{PAGE_BASE}}${{c.page}}.jpg#line=${{c.line}}" target="_blank" rel="noopener" onclick="event.stopPropagation()" class="text-[var(--primary)] hover:underline">Full page ↗</a>` : ""}}
              <span class="${{badgeColor}} font-semibold">${{c.tier}}</span>
              <span class="status-pill">Unreviewed</span>
            </div>
            <div class="text-[var(--muted-foreground)]">Adjudicator: <strong class="text-[var(--foreground)]">${{c.chosen_src}}</strong> (${{escapeHtml(c.adj_raw.slice(0, 24))}})</div>
          </div>
          <div class="space-y-2">
            <img src="${{c.crop_b64}}" class="w-full rounded border border-[var(--border)]" loading="lazy" />
            ${{c.zoom_b64 ? `<img src="${{c.zoom_b64}}" class="max-h-28 rounded border border-[var(--border)]" loading="lazy" />` : ""}}
          </div>
          <div class="space-y-1.5">
            <div class="p-3 rounded bg-[var(--background)] border border-[var(--border)] flex items-baseline gap-2.5"><span class="text-xs mono uppercase tracking-wide text-[var(--muted-foreground)] shrink-0">Final:</span><span class="font-sans text-lg leading-snug text-[var(--foreground)]">${{escapeHtml(c.chosen)}}</span></div>
            ${{c.kind === "dispute" ? `
              <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)] flex items-baseline gap-2.5 text-sm font-sans"><span class="text-xs mono text-[var(--muted-foreground)] shrink-0">Pass A (H):</span><span>${{c.H_diff}}</span></div>
              <div class="p-2 rounded bg-[var(--background)] border border-[var(--border)] flex items-baseline gap-2.5 text-sm font-sans"><span class="text-xs mono text-[var(--muted-foreground)] shrink-0">Pass B (O):</span><span>${{c.O_diff}}</span></div>
            ` : ""}}
          </div>
          <div class="flex flex-wrap items-center gap-2 text-xs">
            <button type="button" data-act="ACCEPT" class="card-btn px-2.5 py-1 rounded border border-[var(--border)]">1: Accept Final</button>
            ${{c.kind === "dispute" ? `
              <button type="button" data-act="H" class="card-btn px-2.5 py-1 rounded border border-[var(--border)]">2: Use H</button>
              <button type="button" data-act="O" class="card-btn px-2.5 py-1 rounded border border-[var(--border)]">3: Use O</button>
            ` : ""}}
            <button type="button" data-act="FLAG" class="card-btn px-2.5 py-1 rounded border border-[var(--border)]">u: Flag / Unsure</button>
            <button type="button" data-act="BAD_CROP" class="card-btn px-2.5 py-1 rounded border border-[var(--border)]">c: Bad crop</button>
            <input type="text" data-field="custom" placeholder="Exact replacement line (sets CUSTOM)..." value="${{escapeHtml(ans?.custom || "")}}" class="flex-1 min-w-[200px] px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)] mono text-xs" />
            <button type="button" class="clear-btn" title="Clear selection" style="display:none">✕ Clear</button>
            <span class="saved-flash mono" aria-live="polite">Saved ✓</span>
          </div>
          <div class="flex items-center gap-2 text-xs">
            <span class="text-[var(--muted-foreground)] shrink-0">Note / Question:</span>
            <input type="text" data-field="note" placeholder="Optional question or context for agent (e.g. crop clipped, check full page)..." value="${{escapeHtml(ans?.note || "")}}" class="flex-1 px-2 py-1 rounded border border-[var(--border)] bg-[var(--background)] text-xs" />
          </div>
        `;
        el.addEventListener("click", () => setFocused(idx, false));
        const customInp = el.querySelector('input[data-field="custom"]');
        const noteInp = el.querySelector('input[data-field="note"]');
        el.querySelectorAll("button[data-act]").forEach(btn => {{
          btn.onclick = (e) => {{
            e.stopPropagation();
            setFocused(idx, false);
            answers[c.id] = {{ action: btn.dataset.act, custom: customInp.value, note: noteInp.value }};
            save();
            syncCardUI(el, c.id, true);
            if (btn.dataset.act === "FLAG" && !noteInp.value.trim()) {{
              noteInp.focus();
            }}
          }};
        }});
        el.querySelector(".clear-btn").onclick = (e) => {{
          e.stopPropagation();
          delete answers[c.id];
          customInp.value = "";
          noteInp.value = "";
          save();
          syncCardUI(el, c.id, true);
        }};
        customInp.addEventListener("change", (e) => {{
          const val = e.target.value;
          if (val.trim()) {{
            answers[c.id] = {{ action: "CUSTOM", custom: val, note: noteInp.value }};
          }} else if (answers[c.id]?.action === "CUSTOM") {{
            if (noteInp.value.trim()) {{
              answers[c.id] = {{ action: "FLAG", custom: "", note: noteInp.value }};
            }} else {{
              delete answers[c.id];
            }}
          }}
          save();
          syncCardUI(el, c.id, true);
        }});
        noteInp.addEventListener("input", (e) => {{
          const noteVal = e.target.value;
          const prev = answers[c.id];
          if (noteVal.trim()) {{
            answers[c.id] = {{ action: prev?.action || "FLAG", custom: customInp.value, note: noteVal }};
          }} else if (prev) {{
            answers[c.id] = {{ action: prev.action, custom: customInp.value, note: "" }};
          }}
          save();
          syncCardUI(el, c.id, false);
        }});
        noteInp.addEventListener("change", () => syncCardUI(el, c.id, true));
        syncCardUI(el, c.id, false);
        root.appendChild(el);
      }});
      setFocused(0, false);
      updateProgress();
    }}

    function escapeHtml(s) {{
      return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
    }}

    document.querySelectorAll("#filters button").forEach(btn => {{
      btn.onclick = () => {{
        currentFilter = btn.dataset.filter;
        render();
      }};
    }});

    document.addEventListener("keydown", (e) => {{
      const t = e.target;
      const inField = t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable);
      if (inField) {{
        // Esc leaves the text field so keyboard navigation resumes immediately.
        if (e.key === "Escape") {{
          e.preventDefault();
          t.blur();
        }}
        return;
      }}
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const cards = document.querySelectorAll("#cards article.review-card");
      if (!cards.length) return;
      if (e.key === "j" || e.key === "n" || e.key === "ArrowRight") {{
        e.preventDefault();
        setFocused(focusedIdx + 1, true);
      }} else if (e.key === "k" || e.key === "p" || e.key === "ArrowLeft") {{
        e.preventDefault();
        setFocused(focusedIdx - 1, true);
      }} else if (e.key === "1" || e.key === "2" || e.key === "3" || e.key === "u" || e.key === "c") {{
        const actMap = {{ "1": "ACCEPT", "2": "H", "3": "O", "u": "FLAG", "c": "BAD_CROP" }};
        const act = actMap[e.key];
        const cardEl = cards[focusedIdx];
        const btn = cardEl?.querySelector(`button[data-act="${{act}}"]`);
        if (btn) {{
          e.preventDefault();
          btn.click();
        }}
      }}
    }});

    document.getElementById("exportBtn").onclick = () => {{
      const blob = new Blob([JSON.stringify({{ work: "{WORK_TAG}", answers }}, null, 2)], {{ type: "application/json" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "{export_slug}_review_answers.json";
      a.click();
    }};
    render();
  </script>
</body>
</html>
"""
    REVIEW_OUT.write_text(html_doc, encoding="utf-8")

    report = {
        "work": WORK_TAG,
        "counts": counts,
        "agree_pct": round(agree_pct, 2),
        "planted_s1": None if (len(review_cards) == 0 and not answers) else {"right": planted_right, "total": planted_total, "wrong": planted_wrong, "unsure": planted_unsure, "details": planted_details},
        "morceus_oov": oov_report,
        "review_html": str(REVIEW_OUT),
        "dispute_cards": len(review_cards),
        "agreed_qa_cards": len(agreed_cards),
    }
    (RESULTS_DIR / f"report_{WORK_TAG}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "morceus_oov"}, indent=2))
    print(f"Morceus OOV: {oov_str}")
    if oov_report.get("oov"):
        print("OOV tokens:", ", ".join(oov_report["oov"][:60]))


if __name__ == "__main__":
    main()
