import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.formats import load_book
from src.textedit import (FIXES, book_text, drop_page_numbers, join_hyphens, join_lines, replace_all,
                          save_edited, separate_words, tidy)


class TidyTests(unittest.TestCase):
    def test_tidy(self):
        text = "\n  Legen\u00add\u00e1v\u00e1 v\u00e1lnak.\u00a0A\u200b legenda  \r\nm\u00edtossz\u00e1 fakul.\n\n\n\n\u00daj bekezd\u00e9s.\t\n"
        self.assertEqual(tidy(text), "Legendává válnak. A legenda\nmítosszá fakul.\n\nÚj bekezdés.")
        self.assertEqual(tidy("Egy.\n\nKettő."), "Egy.\n\nKettő.")


class FixTests(unittest.TestCase):
    def check(self, fix, cases):
        for text, expected, count in cases:
            with self.subTest(text=text):
                self.assertEqual(fix(text), (expected, count))

    def test_join_hyphens(self):
        self.check(join_hyphens, [
            ("amelyek lassan legen-\ndává válnak", "amelyek lassan legendává válnak", 1),
            ("mí-\ntosszá fa- \n  kul", "mítosszá fakul", 2),
            ("fran-\nçais, hő-\nség", "français, hőség", 2),
            ("Kelet-\nEurópa", "Kelet-\nEurópa", 0),  # A capital after the hyphen: a real compound.
            ("1848-\nban", "1848-\nban", 0),
            ("szó -\nvég", "szó -\nvég", 0),
            ("nincs kötőjel\nitt", "nincs kötőjel\nitt", 0),
        ])

    def test_join_lines_keeps_paragraphs(self):
        self.check(join_lines, [
            ("Emlékeket hagynak\nmaguk után.\n\nÚj bekezdés\nfolytatódik.",
             "Emlékeket hagynak maguk után.\n\nÚj bekezdés folytatódik.", 2),
            ("Forog az Idő  \n  Kereke.", "Forog az Idő Kereke.", 1),
            ("Egy bekezdés.\n\nMásik bekezdés.", "Egy bekezdés.\n\nMásik bekezdés.", 0),
            ("Egy sor.", "Egy sor.", 0),
        ])

    def test_separate_words(self):
        self.check(separate_words, [
            ("Az egyik korban – egyesekHarmadik kornak hívták", "Az egyik korban – egyesek Harmadik kornak hívták", 1),
            ("őszÁlló és tavaszÉbredés", "ősz Álló és tavasz Ébredés", 2),
            ("McDonald", "Mc Donald", 1),  # Documented: names like this change too.
            ("Az Idő Kereke forog.", "Az Idő Kereke forog.", 0),
            ("egyesek Harmadik", "egyesek Harmadik", 0),
            ("NASA és ELTE", "NASA és ELTE", 0),
        ])

    def test_drop_page_numbers(self):
        self.check(drop_page_numbers, [
            ("Szöveg vége.\n12\nFolytatás.", "Szöveg vége.\nFolytatás.", 1),
            ("Egy.\n- 12 -\nKettő.\n[13]\nHárom.\n(14)\nNégy.\n— 15 —\nÖt.\n  7  \nHat.",
             "Egy.\nKettő.\nHárom.\nNégy.\nÖt.\nHat.", 5),
        ])

    def test_drop_page_numbers_keeps_numbers_in_text(self):
        for text in ["1848. március 15-én kitört a forradalom.", "3. fejezet", "12 dühös ember",
                     "12345", "Oldal 12", "1984\u00a0könyv"]:
            with self.subTest(text):
                self.assertEqual(drop_page_numbers(text), (text, 0))
        self.assertEqual(drop_page_numbers("Szöveg.\n42\n1848. március 15-én."), ("Szöveg.\n1848. március 15-én.", 1))

    def test_buttons(self):
        self.assertEqual(set(FIXES.values()), {join_hyphens, join_lines, separate_words, drop_page_numbers})


class ReplaceTests(unittest.TestCase):
    def test_literal(self):
        self.assertEqual(replace_all("a.b* axb a.b*", "a.b*", "x"), ("x axb x", 2))
        self.assertEqual(replace_all("ide: X", "X", r"C:\új\1"), (r"ide: C:\új\1", 1))
        self.assertEqual(replace_all("(1) [2]", "(1)", "$&"), ("$& [2]", 1))

    def test_regex_groups(self):
        self.assertEqual(replace_all("anna@posta bela@hiv", r"(\w+)@(\w+)", r"\2: \1", regex=True),
                         ("posta: anna hiv: bela", 2))

    def test_case(self):
        text = "Kerék kerék KERÉK"
        self.assertEqual(replace_all(text, "kerék", "kör"), ("kör kör kör", 3))
        self.assertEqual(replace_all(text, "kerék", "kör", match_case=True), ("Kerék kör KERÉK", 1))
        self.assertEqual(replace_all(text, "k.rék", "kör", regex=True), ("kör kör kör", 3))
        self.assertEqual(replace_all(text, "k.rék", "kör", regex=True, match_case=True), ("Kerék kör KERÉK", 1))

    def test_empty_find(self):
        self.assertEqual(replace_all("szöveg", "", "x"), ("szöveg", 0))
        self.assertEqual(replace_all("szöveg", "", "x", regex=True), ("szöveg", 0))


class SaveTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "Az Idő Kereke.epub"
        self.source.write_bytes(b"original book bytes")

    def test_round_trip(self):
        chapters = [("Első  fejezet", "Szöveg.\n# Nem cím\n## Ez sem\nTovább #nem."),
                    ("", "Második szöveg."),
                    ("Üres", "  \n\n "),
                    ("Harmadik", "Harmadik szöveg.\n\nÚj bekezdés.\nII. fejezet a szövegben.")]
        path = save_edited(self.source, chapters)
        self.assertEqual(path.parent, Path(os.environ["BOOK2SPEECH_DATA"]) / "edited")
        self.assertRegex(path.name, r"^az-id-kereke-[0-9a-f]{8}\.txt$")
        self.assertEqual(self.source.read_bytes(), b"original book bytes")
        loaded = load_book(path).chapters
        self.assertEqual([c.title for c in loaded], ["Első fejezet", "Chapter 2", "Harmadik"])
        first = loaded[0].text
        self.assertNotIn("#", first.replace("#nem", ""))
        self.assertEqual(first.split(), ["Szöveg.", "Nem", "cím", "Ez", "sem", "Tovább", "#nem."])
        self.assertEqual(loaded[1].text, "Második szöveg.")
        self.assertEqual(loaded[2].text, "Harmadik szöveg.\n\nÚj bekezdés.\nII. fejezet a szövegben.")

    def test_same_text_same_file(self):
        first = save_edited(self.source, [("A", "Egy.")])
        self.assertEqual(save_edited(self.source, [("A", "Egy.")]), first)
        self.assertNotEqual(save_edited(self.source, [("A", "Kettő.")]), first)

    def test_nothing_left(self):
        for chapters in ([], [("Cím", "")], [("Cím", " \n "), ("", "\n")]):
            with self.subTest(chapters):
                with self.assertRaises(ValueError):
                    book_text(chapters)
                with self.assertRaises(ValueError):
                    save_edited(self.source, chapters)
        edited = Path(os.environ["BOOK2SPEECH_DATA"]) / "edited"
        self.assertEqual(list(edited.glob("*")) if edited.exists() else [], [])


if __name__ == "__main__":
    unittest.main()
