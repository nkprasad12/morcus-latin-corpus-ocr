# morcus-latin-corpus-ocr

Public-domain classical Latin texts freshly digitized from pre-1931 scholarly scans for [Morcus Net](https://morcus.net).

## Digitization & QA Methodology

Each work is digitized from verified public-domain editions (e.g., 19th-century Teubner and Weidmann scans on Internet Archive / MDZ) using a multi-stage verification pipeline:

1. **Blind dual-pass VLM transcription:** Two independent vision-language models (Pass A and Pass B) transcribe every page diplomatically without seeing each other's output.
2. **Automated alignment & blind crop adjudication:** Pages are aligned line-by-line (`scripts/diff_and_prep_adj.py`), differences are classified (`S0–S4`), and every non-cosmetic dispute is cropped at 2.5× with margin markers and adjudicated blind (`A`/`B` order randomized) alongside 6 planted synthetic `S1` QA items.
3. **Morphological OOV sweep & human review:** Assembled text is swept against Morcus's native Rust Morceus analyzer (`scripts/assemble_and_review.py`), and every dispute plus a 25-line random agreed-line sample is reviewed by a human against page crops before committing here.

## Repository Layout

- `manifest.json` — index of all reviewed works, edition metadata, row/word counts, and review status.
- `works/*.json` — normalized Morcus-ready JSON files (`meter`, `textParts`, and `rows: [[ref, text], ...]` with optional 3rd metadata object e.g. `{"speaker": "Corydon", "speakerAbbr": "C."}` for dialogue turns, `{"lacuna": true}` for editorial lacuna lines, and `{"indent": true}` for indented pentameters in elegiac couplets).
- `diplomatic/<run>/` — page-faithful transcripts (`pages/p*.txt`), compact line-level audit log (`provenance.jsonl`, omitting redundant per-pass copies on `AGREE` lines), QA summary (`report.json`), and (where available) Tesseract word-box TSVs (`tesseract/p*.tsv`) paired with `page_geometry.jsonl` (mapping printed pages to pipeline/PDF/IIIF pages and pixel dimensions) so line offsets and printed margin numbers can be recovered later without re-OCR.
- `scripts/` — reusable alignment, cropping, adjudication assembly, and review HTML generation scripts. `scripts/line_locator.py` locates each transcribed line on the page scan for the review crops (Tesseract `lat+grc` on the inner page area when the stored TSV is unusable; monotonic line alignment; apparatus, two-column and margin-speck handling; word-box zoom windows; a per-card `crop_conf`). Tests: `python -m unittest discover -s scripts/tests`.

## Works Included

| Work | PHI ID | Edition | Verses / Rows | Words | Dual-Pass Agree | Status |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| Nemesianus, *Eclogae* I–IV | `LAT1337.001` | Baehrens 1881 (PLM III, pp. 176–190) | 319 | 2,117 | 100.0% | Human-reviewed (2026-11-29) |
| Nemesianus, *Cynegetica* | `LAT1337.002` | Baehrens 1881 (PLM III, pp. 190–202) | 325 | 1,999 | 100.0% | Human-reviewed (2026-11-29) |
| *Disticha Catonis* (+ Appendix, Monosticha, Ex Columbano) | `LAT1351.001` | Baehrens 1881 (PLM III, pp. 214–240) | 462 | 2,939 | 99.79% | Human-reviewed (2026-11-29) |
| Incertus, *Laus Pisonis* | `LAT0911.001` | Baehrens 1879 (PLM I, pp. 225–236) | 261 | 1,685 | 100.0% | Human-reviewed (2026-11-29) |
| Pseudo-Ovid, *Nux* | `LAT0959.013` | Baehrens 1879 (PLM I, pp. 90–96) | 182 | 1,182 | 99.45% | Human-reviewed (2026-11-29) |
| Pseudo-Ovid, *Consolatio ad Liviam* | `LAT0959.015` | Baehrens 1879 (PLM I, pp. 104–121) | 474 | 3,011 | 99.37% | Human-reviewed (2026-11-29) |
| T. Calpurnius Siculus, *Eclogae* I–VII | `LAT1224.001` | Baehrens 1881 (PLM III, pp. 69–102) | 758 | 5,043 | 99.22% | Human-reviewed (2026-11-29) |
| Baebius Italicus, *Ilias Latina* | `LAT0890.001` | Baehrens 1881 (PLM III, pp. 7–59) | 1,072 | 6,614 | 99.35% | Human-reviewed (2026-11-29) |
| Incertus, *Carmina Priapea* (80 poems) | `LAT1103.001` | Baehrens 1879 (PLM I, pp. 58–87) | 570 | 3,116 | 98.92% | Human-reviewed (2026-11-30) |
| Sulpicia, *De Statu Rei Publicae* | `LAT1023.002` | Baehrens 1883 (PLM V, pp. 93–97) | 71 | 466 | 100.0% | Human-reviewed (2026-11-30) |
| Quintus Ennius, *Scenica* (25 plays / incerta) | `LAT0043.005` | Vahlen 1903 (*Enn. Poes. Rel.*², pp. 118–203) | 433 | 2,686 | 99.75% | Human-reviewed (2026-11-30) |
| Apuleius Madaurensis, *De Platone et Eius Dogmate* (Bks I–II) | `LAT1212.009` | Thomas 1908 (Teubner III, pp. 82–134) | 46 | 8,958 | 99.57% | Human-reviewed (2026-12-01) |
| Quintus Ennius, *Annales* (Libri I–XVIII, Libri Incerti) | `LAT0043.001` | Vahlen 1903 (*Enn. Poes. Rel.*², pp. 1–117) | 638 | 3,665 | 99.55% | Human-reviewed (2026-12-01) |
| Pseudo-Ovid, *Argumenta Aeneidis, Decasticha* (Praef., I–XII) | `LAT3211.001` | Riese 1894 (*AL* I.1², c. 1, pp. 7–15) | 130 | 797 | 99.48% | Human-reviewed (2026-12-01) |
| Pseudo-Ovid, *Argumenta Aeneidis, Monosticha* (I–XII) | `LAT3211.002` | Riese 1894 (*AL* I.1², c. 1.Ia–XIIa, pp. 8–15) | 12 | 72 | 99.48% | Human-reviewed (2026-12-01) |
| Pseudo-Ovid, *Tetrasticha in Vergilii Bucolica et Georgica* (partial) | `LAT3211.003` | Riese 1894 (*AL* I.1², c. 2, pp. 16–17) | 24 | 144 | 99.48% | Human-reviewed (2026-12-01) |
| M. Terentius Varro, *De Vita Populi Romani* (Libri I–IIII) | `LAT0684.007` | Kettner 1863 (pp. 21–42) | 122 | 2,161 | 99.44% | Human-reviewed (2026-12-01) |
| Marcus Valerius Probus, *De Notis Iuris* (dub.) | `LAT0996.002` | Krüger 1878 (*Collectio* II, pp. 142–148) | 138 | 1,370 | 99.00% | Human-reviewed (2026-12-02) |
| Sextus Pomponius, *Liber Regularum, fragmentum* | `LAT1321.002` | Krüger 1878 (*Collectio* II, p. 148) | 1 | 18 | 99.00% | Human-reviewed (2026-12-02) |
| L. Licinius Crassus, *Orationes* | `LAT0500.001` | Meyer 1842 (*ORF*², pp. 291–317) | 29 | 592 | 99.06% | Human-reviewed (2026-12-06) |
