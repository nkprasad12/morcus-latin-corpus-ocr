"""Unit tests for scripts/line_locator.py (run: python -m unittest discover -s scripts/tests)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import line_locator as LL  # noqa: E402

TSV_HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"

IMG_W, IMG_H = 1400, 2400


def make_tsv(lines):
    """lines: list of (top, height, [(left, text), ...]); word width = 18 px per char."""
    rows = [TSV_HEADER]
    for ln_no, (top, height, words) in enumerate(lines, 1):
        for w_no, (left, text) in enumerate(words, 1):
            width = 18 * len(text)
            rows.append(f"5\t1\t1\t1\t{ln_no}\t{w_no}\t{left}\t{top}\t{width}\t{height}\t90\t{text}")
    return "\n".join(rows) + "\n"


def words_from_text(text, left=100, gap=14):
    out, x = [], left
    for w in text.split():
        out.append((x, w))
        x += 18 * len(w) + gap
    return out


def body_lines(texts, top=200, pitch=50, height=30, left=100):
    return [(top + k * pitch, height, words_from_text(t, left=left)) for k, t in enumerate(texts)]


def cy_of(loc):
    l, t, r, b = loc["box"]
    return (t + b) / 2.0


class MonotonicAlignmentTest(unittest.TestCase):
    def test_duplicate_short_headings_follow_page_order(self):
        texts = [
            "Magistro meo.",
            "Quod mihi scripsisti de oratione tua gratissimum fuit valde",
            "Ad M. Caes. ii. 13",
            "Domino meo.",
            "Ego vero cotidie te desidero et epistulas tuas exspecto",
            "Magistro meo.",
            "Vale mi magister carissime et iucundissime semper",
        ]
        tess = LL.parse_tsv(make_tsv(body_lines(texts)))
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        expected_cy = [200 + k * 50 + 15 for k in range(len(texts))]
        self.assertEqual([cy_of(lc) for lc in locs], expected_cy)
        # The second "Magistro meo." must not snap to the first occurrence.
        self.assertEqual(cy_of(locs[5]), 200 + 5 * 50 + 15)

    def test_near_duplicate_numeral_headings(self):
        texts = [
            "Ex lib. XVII.",
            "Romani legatos ad regem miserunt qui pacem peterent",
            "Ex lib. XVIII.",
            "Hannibal interim in Apulia hiemabat cum exercitu suo",
        ]
        # TSV for the 2nd heading has trailing speck noise, as on real scans.
        lines = body_lines(texts)
        lines[2] = (lines[2][0], 30, words_from_text("Ex. lib. XVIII, 3"))
        tess = LL.parse_tsv(make_tsv(lines))
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        self.assertEqual(cy_of(locs[0]), 215)
        self.assertEqual(cy_of(locs[2]), 315)

    def test_merged_heading_and_verse_share_one_printed_line(self):
        texts = [
            "Prima linea versuum hic incipit et pergit longius",
            "I",
            "Astrorumque globos et lucida sidera caeli",
            "Tertia linea versuum hic sequitur et finitur",
        ]
        printed = [texts[0], "I Astrorumque globos et lucida sidera caeli", texts[3]]
        tess = LL.parse_tsv(make_tsv(body_lines(printed)))
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        self.assertEqual(cy_of(locs[1]), cy_of(locs[2]))
        self.assertEqual(cy_of(locs[2]), 265)

    def test_weak_match_far_from_strong_neighbours_is_dropped(self):
        texts = [f"Linea {k} textus principalis satis longa ut congruat bene" for k in range(6)]
        texts[3] = "rem in sin"
        lines = body_lines(texts[:3] + ["xx yy zz"] + texts[4:])
        # A note far below the text happens to contain the garbled line's words.
        lines.append((1500, 30, words_from_text("cf. rem in sinu codd.")))
        tess = LL.parse_tsv(make_tsv(lines))
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        self.assertEqual(cy_of(locs[3]), 200 + 3 * 50 + 15)

    def test_unmatched_line_fills_free_tsv_line_between_anchors(self):
        texts = [
            "Prima linea textus Latini satis longa ut bene congruat",
            "ὁ δὲ ἀνὴρ εἶπεν ὅτι οὐκ ἔστιν οὐδὲν τοιοῦτον",
            "Tertia linea textus Latini satis longa ut bene congruat",
        ]
        printed = [texts[0], "6 8e avnp eimev Gti ovk Eotiv ovdev", texts[2]]
        tess = LL.parse_tsv(make_tsv(body_lines(printed)))
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        self.assertEqual(cy_of(locs[1]), 265)
        self.assertIn(locs[1]["method"], ("match", "fill"))


class ApparatusTest(unittest.TestCase):
    def _page(self):
        main = [f"Linea textus principalis numero {k} cum verbis pluribus" for k in range(1, 9)]
        app = [
            "1 numero] numeris codd. cf. Linea textus principalis numero 7 cum verbis pluribus",
            "3 pluribus] plurimis B, om. A",
            "5 verbis] uerbis P rec. manus",
        ]
        lines = body_lines(main, top=200, pitch=60, height=34)
        lines += [(1500 + k * 36, 20, words_from_text(t)) for k, t in enumerate(app)]
        return main, LL.parse_tsv(make_tsv(lines))

    def test_apparatus_detected(self):
        _main, tess = self._page()
        lay = LL.build_layout(tess, IMG_W, IMG_H)
        self.assertIsNotNone(lay["apparatus_top"])
        self.assertGreater(lay["apparatus_top"], 200 + 7 * 60 + 34)
        self.assertLessEqual(lay["apparatus_top"], 1500)

    def test_quoted_line_matches_main_text_not_apparatus(self):
        main, tess = self._page()
        locs = LL.locate_page_lines(main, tess, IMG_W, IMG_H)
        self.assertEqual(cy_of(locs[6]), 200 + 6 * 60 + 17)

    def test_trailing_unmatched_line_does_not_land_in_apparatus(self):
        main, tess = self._page()
        texts = main + ["Haec linea in tabula Tesseract omnino deest"]
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        lay = LL.build_layout(tess, IMG_W, IMG_H)
        self.assertLess(cy_of(locs[-1]), lay["apparatus_top"])
        self.assertEqual(locs[-1]["conf"], "low")


class TwoColumnTest(unittest.TestCase):
    def test_merged_columns_are_split_and_read_column_by_column(self):
        left = ["Seleukus w Kolchach", "krolujac zwyciestwo znaczne", "odniosl z nieprzyjaciela Kol-",
                "chowie zawdzieczajac prace"]
        right = ["Seleucus Colchorum rex", "ingentem de hostibus victo-", "riam reportavit Huius la-",
                 "bores atque aerumnas Col-"]
        top_text = ["Linea communis supra columnas posita et satis longa"]
        lines = body_lines(top_text, top=150)
        for k, (lt, rt) in enumerate(zip(left, right)):
            words = words_from_text(lt, left=40) + words_from_text(rt, left=700)
            lines.append((250 + k * 55, 32, words))
        tess = LL.parse_tsv(make_tsv(lines))
        texts = top_text + left + right
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        for k in range(4):
            lloc, rloc = locs[1 + k], locs[5 + k]
            self.assertEqual(cy_of(lloc), cy_of(rloc))
            self.assertEqual(cy_of(lloc), 250 + k * 55 + 16)
            self.assertLess(lloc["box"][2], 700)  # left segment ends before the gutter
            self.assertGreaterEqual(rloc["box"][0], 700)  # right segment starts at the gutter
            self.assertEqual(lloc["conf"], "high")
            self.assertEqual(rloc["conf"], "high")

    def test_columns_returned_as_separate_tsv_lines(self):
        left = ["Prima linea columnae sinistrae", "Secunda linea columnae sinistrae",
                "Tertia linea columnae sinistrae", "Quarta linea columnae sinistrae"]
        right = ["First line of the right column", "Second line of the right column",
                 "Third line of the right column", "Fourth line of the right column"]
        lines = []
        for k, (lt, rt) in enumerate(zip(left, right)):
            lines.append((300 + k * 50, 30, words_from_text(lt, left=40)))
            lines.append((300 + k * 50, 30, words_from_text(rt, left=760)))
        # Separate TSV lines (different line_num) at the same height, interleaved by y.
        tess = LL.parse_tsv(make_tsv(lines))
        locs = LL.locate_page_lines(left + right, tess, IMG_W, IMG_H)
        for k in range(4):
            self.assertEqual(cy_of(locs[k]), 300 + k * 50 + 15)
            self.assertEqual(cy_of(locs[4 + k]), 300 + k * 50 + 15)
            self.assertGreaterEqual(locs[4 + k]["box"][0], 760)

    def test_single_column_page_is_not_split(self):
        texts = [f"Linea {k} textus continui sine columnis et sine intervallo" for k in range(10)]
        tess = LL.parse_tsv(make_tsv(body_lines(texts)))
        lay = LL.build_layout(tess, IMG_W, IMG_H)
        self.assertFalse(lay["columns"])


class TrimAndZoomTest(unittest.TestCase):
    def test_margin_specks_and_marginalia_are_trimmed(self):
        texts = [f"Linea {k} textus principalis cum verbis pluribus" for k in range(6)]
        lines = body_lines(texts, top=200, left=200)
        t, h, words = lines[2]
        lines[2] = (t, h, [(20, "Vat."), (150, "|")] + words + [(1330, "}")])
        tess = LL.parse_tsv(make_tsv(lines))
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        l, _t, r, _b = locs[2]["box"]
        self.assertEqual(l, 200)
        self.assertLess(r, 1330)

    def test_tag_only_dispute_has_no_zoom(self):
        loc = {"box": (100, 200, 900, 230), "words": [], "conf": "high"}
        self.assertTrue(LL.is_tag_only_dispute("<p/> Seleucus Colchorum rex", "<p/>Seleucus Colchorum rex"))
        self.assertIsNone(LL.zoom_window(IMG_W, IMG_H, loc, "<p/>Seleucus Colchorum rex", "<head>Seleucus Colchorum rex</head>"))
        self.assertIsNone(LL.zoom_window(IMG_W, IMG_H, loc, "<p/> Ad M. Caes.", "Ad M. Caes."))

    def test_zoom_window_uses_word_boxes(self):
        text = "ducere adversus Pompeium neque in aciem descensurum eum credebat"
        tess = LL.parse_tsv(make_tsv([(200, 30, words_from_text(text))]))
        loc = LL.locate_page_lines([text], tess, IMG_W, IMG_H)[0]
        other = text.replace("descensurum", "descendurum")
        win = LL.zoom_window(IMG_W, IMG_H, loc, text, other)
        self.assertIsNotNone(win)
        word = next(w for w in loc["words"] if w["text"] == "descensurum")
        self.assertLess(win[0], word["l"])
        self.assertGreater(win[2], word["r"])
        self.assertLess(win[2] - win[0], loc["box"][2] - loc["box"][0])

    def test_zoom_window_keeps_line_final_numeral(self):
        text = "Haec acta sunt a. d. VIIII"
        tess = LL.parse_tsv(make_tsv([(200, 30, words_from_text(text, left=900))]))
        loc = LL.locate_page_lines([text], tess, IMG_W, IMG_H)[0]
        win = LL.zoom_window(IMG_W, IMG_H, loc, text, "Haec acta sunt a. d. VIII")
        self.assertIsNotNone(win)
        self.assertGreaterEqual(win[2], loc["box"][2])

    def test_spacing_only_dispute_keeps_zoom(self):
        text = "Ἀκυιτανοὺς δ’ οὕσπερ κἀκεῖνος Iulius Caesar dixit"
        tess = LL.parse_tsv(make_tsv([(200, 30, words_from_text(text))]))
        loc = LL.locate_page_lines([text], tess, IMG_W, IMG_H)[0]
        self.assertIsNotNone(LL.zoom_window(IMG_W, IMG_H, loc, text, text.replace("δ’ οὕσπερ", "δ’οὕσπερ")))

    def test_dot_run_difference_covers_whole_run(self):
        ref = "Sed haec . . . . . . nefaria fuerunt omnia et cetera multa"
        other = "Sed haec . . . . nefaria fuerunt omnia et cetera multa"
        tess = LL.parse_tsv(make_tsv([(200, 30, words_from_text("Sed haec nefaria fuerunt omnia et cetera multa"))]))
        loc = LL.locate_page_lines([ref], tess, IMG_W, IMG_H)[0]
        win = LL.zoom_window(IMG_W, IMG_H, loc, ref, other)
        self.assertIsNotNone(win)
        haec = next(w for w in loc["words"] if w["text"] == "haec")
        nefaria = next(w for w in loc["words"] if w["text"] == "nefaria")
        self.assertLessEqual(win[0], haec["r"])
        self.assertGreaterEqual(win[2], nefaria["l"])

    def test_whole_line_difference_has_no_zoom(self):
        loc = {"box": (100, 200, 900, 230), "words": [], "conf": "high"}
        self.assertIsNone(LL.zoom_window(IMG_W, IMG_H, loc, "abcdefgh ijklmnop", "zyxwvuts rqponmlk"))


class MiscTest(unittest.TestCase):
    def test_needs_reocr(self):
        tess = LL.parse_tsv(make_tsv(body_lines(["Latina linea una", "Latina linea altera"])))
        self.assertTrue(LL.needs_reocr(["Latina linea una"], []))
        self.assertTrue(LL.needs_reocr(["Latina linea una", "ἀνὴρ εἶπεν"], tess))
        self.assertFalse(LL.needs_reocr(["Latina linea una", "Latina linea altera"], tess))

    def test_no_tsv_falls_back_inside_page(self):
        texts = [f"Linea {k}" for k in range(5)]
        locs = LL.locate_page_lines(texts, [], IMG_W, IMG_H)
        cys = [cy_of(lc) for lc in locs]
        self.assertEqual(cys, sorted(cys))
        self.assertTrue(all(lc["conf"] == "low" for lc in locs))

    def test_render_line_crop_marks_line_centre(self):
        img = Image.new("RGB", (400, 600), "white")
        crop = LL.render_line_crop(img, (50, 300, 350, 330))
        self.assertEqual(crop.width, 1000)
        cy = int(round((315 - (300 - int(34 * 1.4))) * 2.5))
        r, g, b = crop.getpixel((10, cy))
        self.assertGreater(r, 150)
        self.assertLess(g, 80)


class TesseractCacheTest(unittest.TestCase):
    """B1/B2/S3: the re-OCR cache is per image, atomic, and never holds degraded output."""

    TEXTS = ["Linea Latina una satis longa", "ἀνὴρ εἶπεν ὅτι οὐκ ἔστιν"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.img = Image.new("RGB", (300, 400), "white")
        self.tsv = make_tsv(body_lines(["Linea Latina una satis longa", "ἀνὴρ εἶπεν ὅτι οὐκ ἔστιν"]))

    def tearDown(self):
        self.tmp.cleanup()

    def test_cache_is_written_atomically_and_reused_for_the_same_image(self):
        cache = self.dir / "work_a" / "p001.tsv"
        with mock.patch.object(LL, "run_tesseract", return_value=(self.tsv, LL.parse_tsv(self.tsv))) as run:
            lines, src = LL.page_tess_lines(self.TEXTS, self.img, None, cache)
            self.assertEqual((src, run.call_count), ("ocr", 1))
            lines2, src2 = LL.page_tess_lines(self.TEXTS, self.img, None, cache)
            self.assertEqual((src2, run.call_count), ("cache", 1))
        self.assertEqual(len(lines), len(lines2))
        self.assertTrue(cache.with_name("p001.tsv.json").is_file())
        self.assertEqual([p.name for p in cache.parent.iterdir() if p.suffix == ".tmp"], [])

    def test_cache_from_a_different_image_is_ignored(self):
        cache = self.dir / "shared" / "p001.tsv"
        other = Image.new("RGB", (300, 400), "white")
        other.putpixel((5, 5), (0, 0, 0))
        with mock.patch.object(LL, "run_tesseract", return_value=(self.tsv, LL.parse_tsv(self.tsv))) as run:
            LL.page_tess_lines(self.TEXTS, self.img, None, cache)
            _lines, src = LL.page_tess_lines(self.TEXTS, other, None, cache)
        self.assertEqual((src, run.call_count), ("ocr", 2))
        self.assertIsNone(LL.read_cached_tsv(cache, self.img))  # overwritten for the other image

    def test_missing_greek_traineddata_fails_loudly_and_caches_nothing(self):
        cache = self.dir / "w" / "p001.tsv"
        with mock.patch.object(LL, "available_langs", return_value=frozenset({"lat", "eng"})):
            with self.assertRaises(LL.TesseractError):
                LL.page_tess_lines(self.TEXTS, self.img, None, cache)
        self.assertFalse(cache.exists())

    def test_language_error_on_stderr_with_exit_0_is_an_error(self):
        fake = subprocess.CompletedProcess([], 0, stdout=b"level\tpage_num\n", stderr=b"Failed loading language 'grc'")
        with mock.patch.object(LL, "available_langs", return_value=frozenset({"lat", "grc"})), \
                mock.patch.object(LL.subprocess, "run", return_value=fake):
            with self.assertRaises(LL.TesseractError):
                LL.run_tesseract(self.img)

    def test_no_ocr_for_pages_without_text_and_empty_ocr_is_none(self):
        with mock.patch.object(LL, "run_tesseract", return_value=("", [])) as run:
            self.assertEqual(LL.page_tess_lines([], self.img, None, None), ([], "none"))
            self.assertEqual(run.call_count, 0)
            self.assertEqual(LL.page_tess_lines(self.TEXTS, self.img, None, None), ([], "none"))
            self.assertEqual(run.call_count, 1)
        self.assertFalse(LL.needs_reocr([], []))


class ReviewFixesTest(unittest.TestCase):
    def test_runs_of_unmatched_words_share_the_gap(self):
        tsv_words = [{"text": "Alpha", "l": 100, "r": 200}, {"text": "Omega", "l": 700, "r": 800}]
        xs = LL._map_words_to_boxes(["Alpha", "miss1", "miss2", "miss3", "Omega"], tsv_words, 50, 900)
        self.assertEqual(xs[0], (100, 200))
        self.assertEqual(xs[4], (700, 800))
        mids = xs[1:4]
        self.assertAlmostEqual(mids[0][0], 200)
        self.assertAlmostEqual(mids[-1][1], 700)
        for a, b in zip(mids, mids[1:]):
            self.assertAlmostEqual(a[1], b[0])
        self.assertTrue(all(b - a > 100 for a, b in mids))

    def test_interpolation_does_not_jump_across_columns(self):
        left = ["Gallia est omnis divisa in partes", "quarum unam incolunt Belgae aliam",
                "Aquitani tertiam qui ipsorum lingua", "Celtae nostra Galli appellantur",
                "hi omnes lingua institutis legibus", "inter se differunt Gallos ab Aquitanis"]
        right = ["All Gaul is divided into three parts", "one of which the Belgae inhabit",
                 "the Aquitani another, those who in", "their own language are called Celts",
                 "in ours Gauls, the third. All these", "differ from each other in language"]
        lines = []
        for k in range(6):
            words = words_from_text(right[k], left=760)
            if k < 5:  # the last left-column line is missing from the TSV
                words = words_from_text(left[k], left=40) + words
            lines.append((200 + k * 60, 30, words))
        tess = LL.parse_tsv(make_tsv(lines))
        locs = LL.locate_page_lines(left + right, tess, IMG_W, IMG_H)
        self.assertEqual(locs[5]["method"], "interp")
        self.assertAlmostEqual(cy_of(locs[5]), 200 + 5 * 60 + 15, delta=10)
        self.assertLess(locs[5]["box"][2], 760)  # stays in the left column

    def test_two_separate_two_column_stretches(self):
        def block(top, tag):
            lt = [f"{tag} sinistra linea {k} satis longa" for k in range(4)]
            rt = [f"{tag} right column line {k} long" for k in range(4)]
            rows = [(top + k * 50, 30, words_from_text(lt[k], left=40) + words_from_text(rt[k], left=760)) for k in range(4)]
            return lt, rt, rows
        l1, r1, rows1 = block(200, "Alpha")
        head = "CAPUT SECUNDUM DE REBUS GESTIS IN ITALIA ET IN GALLIA"
        l2, r2, rows2 = block(500, "Beta")
        lines = rows1 + [(420, 30, words_from_text(head, left=200))] + rows2
        tess = LL.parse_tsv(make_tsv(lines))
        texts = l1 + r1 + [head] + l2 + r2
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        for k in range(4):
            self.assertEqual(cy_of(locs[k]), 200 + k * 50 + 15)
            self.assertEqual(cy_of(locs[4 + k]), 200 + k * 50 + 15)
            self.assertEqual(cy_of(locs[9 + k]), 500 + k * 50 + 15)
            self.assertEqual(cy_of(locs[13 + k]), 500 + k * 50 + 15)
        self.assertEqual(cy_of(locs[8]), 435)

    def test_display_title_does_not_make_the_body_an_apparatus(self):
        lines = [(450, 58, words_from_text("INCIPIT LIBER")), (540, 56, words_from_text("PRIMUS FELICITER"))]
        lines += [(640 + k * 50, 32, words_from_text(f"Linea {k} textus principalis cum verbis pluribus")) for k in range(4)]
        tess = LL.parse_tsv(make_tsv(lines))
        self.assertIsNone(LL.build_layout(tess, IMG_W, IMG_H)["apparatus_top"])

    def test_one_letter_heading_is_never_high_confidence(self):
        texts = ["Prima linea versuum hic incipit et pergit longius", "I",
                 "Astrorumque globos et lucida sidera caeli"]
        printed = [texts[0], "I Astrorumque globos et lucida sidera caeli"]
        tess = LL.parse_tsv(make_tsv(body_lines(printed)))
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        self.assertEqual(locs[1]["method"], "match")
        self.assertEqual(locs[1]["conf"], "medium")

    def test_marginal_number_dispute_is_not_tag_only_but_has_no_zoom(self):
        a, b = "<m>12</m> Gallia est omnis divisa", "<m>13</m> Gallia est omnis divisa"
        self.assertFalse(LL.is_tag_only_dispute(a, b))
        self.assertTrue(LL.is_tag_only_dispute("<p/>Gallia est", "<p/> Gallia est"))
        loc = {"box": (100, 200, 900, 230), "words": [], "conf": "high"}
        self.assertIsNone(LL.zoom_window(IMG_W, IMG_H, loc, a, b))


class DotRunAndAltReadingTest(unittest.TestCase):
    """Zoom over dot runs Tesseract didn't read; headings printed on the next line's row."""

    PROSE = ["Linea prima textus pleni per totam paginae latitudinem currit",
             "Linea secunda textus pleni per totam paginae latitudinem currit"]

    def _page(self, words, dot_xs):
        """Two full-width prose lines (the text block) above a line with dots Tesseract missed."""
        img = Image.new("RGB", (IMG_W, 400), (235, 230, 215))
        d = ImageDraw.Draw(img)
        rows = [(100 + 50 * k, 30, words_from_text(t, left=100)) for k, t in enumerate(self.PROSE)]
        for _top, _h, ws in rows:
            for x, w in ws:
                d.rectangle([x, _top + 2, x + 18 * len(w) - 4, _top + 28], fill=(40, 40, 40))
        for x, w in words:
            d.rectangle([x, 202, x + 18 * len(w) - 4, 228], fill=(40, 40, 40))
        for x in dot_xs:
            d.ellipse([x, 222, x + 5, 227], fill=(30, 30, 30))
        tess = LL.parse_tsv(make_tsv(rows + [(200, 30, words)]))
        return img, tess

    def _page_with_dots(self, dot_xs, words_left):
        return self._page(words_from_text("t scelera nefaria fie", left=words_left), dot_xs)

    def test_leading_dot_run_zoom_covers_the_whole_run(self):
        dots = [100 + 36 * k for k in range(11)]
        img, tess = self._page_with_dots(dots, words_left=520)
        ref = " ".join(["."] * 11) + " t scelera nefaria fie"
        other = " ".join(["."] * 9) + " t scelera nefaria fie"
        loc = LL.locate_page_lines(self.PROSE + [ref], tess, IMG_W, 400, img)[2]
        self.assertGreaterEqual(loc["box"][0], 500)  # Tesseract's line starts after the dots
        win = LL.zoom_window(IMG_W, 400, loc, ref, other, img=img)
        self.assertIsNotNone(win)
        self.assertLessEqual(win[0], dots[0])
        self.assertGreaterEqual(win[2], 520)
        # Without the image the window would stop near the words.
        blind = LL.zoom_window(IMG_W, 400, loc, ref, other)
        self.assertGreater(blind[0], dots[0])

    def test_trailing_dot_run_zoom_covers_the_whole_run(self):
        dots = [560 + 40 * k for k in range(9)]
        img, tess = self._page(words_from_text("Naides et Latii Faunus", left=100), dots)
        ref = "Naides et Latii Faunus " + " ".join(["."] * 9)
        other = "Naides et Latii Faunus " + " ".join(["."] * 8)
        loc = LL.locate_page_lines(self.PROSE + [ref], tess, IMG_W, 400, img)[2]
        win = LL.zoom_window(IMG_W, 400, loc, ref, other, img=img)
        self.assertIsNotNone(win)
        self.assertGreaterEqual(win[2], dots[-1] + 5)
        self.assertLessEqual(win[0], dots[0])

    def test_full_stop_next_to_a_quote_difference_is_not_a_dot_run(self):
        img, tess = self._page(words_from_text("gentiam.’ Cf. XXX.", left=100), [])
        loc = LL.locate_page_lines(self.PROSE + ["gentiam.’ Cf. XXX."], tess, IMG_W, 400, img)[2]
        win = LL.zoom_window(IMG_W, 400, loc, "gentiam.' Cf. XXX.", "gentiam.’ Cf. XXX.", img=img)
        self.assertIsNotNone(win)

    def test_heading_printed_with_the_next_line_is_found_through_the_other_reading(self):
        texts = ["RELIQVIAE CARMINUM", "<head>[V]</head>", "[Astrorumque globos et sidera maximus Atlans",
                 "protulit in populos, humeris uirtutis et omnes"]
        alts = [None, "[V] [Astrorumque globos et sidera maximus Atlans", None, None]
        printed = [texts[0], texts[2], texts[3]]
        tess = LL.parse_tsv(make_tsv(body_lines(printed)))
        without = LL.locate_page_lines(texts, tess, IMG_W, IMG_H)
        self.assertEqual(without[1]["method"], "interp")  # between rows: neither line
        locs = LL.locate_page_lines(texts, tess, IMG_W, IMG_H, alt_texts=alts)
        self.assertEqual(cy_of(locs[1]), cy_of(locs[2]))
        self.assertEqual(cy_of(locs[1]), 265)
        self.assertTrue(locs[1]["matched_alt"])
        self.assertFalse(locs[2]["matched_alt"])
        # The readings differ by a whole verse: the line crop shows it, no close-up.
        self.assertIsNone(LL.zoom_window(IMG_W, IMG_H, locs[1], texts[1], alts[1]))


if __name__ == "__main__":
    unittest.main()
