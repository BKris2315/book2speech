import builtins
import unittest
from unittest.mock import patch

from src.hungarian import spoken_numbers

try:
    import zyphra_textnorm
except ImportError:
    zyphra_textnorm = None


@unittest.skipUnless(zyphra_textnorm, "needs zyphra-textnorm")
class SpokenNumbersTests(unittest.TestCase):
    def check(self, cases):
        for text, spoken in cases.items():
            with self.subTest(text):
                self.assertEqual(spoken_numbers(text), spoken)

    def test_amounts(self):
        self.check({
            "3,5 óra múlva": "három egész öt tized óra múlva",
            "2,5-szer": "két egész öt tizedszer",
            "0,75-ös": "nulla egész hetvenöt századas",
            "2,75 km": "két egész hetvenöt század kilométer",
            "10.000 forint": "tízezer forint",
            "10 000 forint": "tízezer forint",
            "2 000 000-an": "kétmillióan",
            "A 25%-a": "A huszonöt százaléka",
            "12,5%-os": "tizenkét egész öt tized százalékos",
        })

    def test_suffixes(self):
        self.check({
            "1956-ban 23 ember": "ezerkilencszázötvenhatban huszonhárom ember",
            "3-an, 7-en, 100-an, 1000-en": "hárman, heten, százan, ezren",
            "3-adik, 16-odik, 5-ödikén": "harmadik, tizenhatodik, ötödikén",
            "5-6-an": "öt-hatan",
            "14.30-kor": "tizennégy óra harminckor",
        })

    def test_dates(self):
        self.check({
            "1848. március 15-én": "ezernyolcszáznegyvennyolc március tizenötödikén",
            "1848. március 15-i": "ezernyolcszáznegyvennyolc március tizenötödiki",
            "május 1-i": "május elsejei",
            "december 31-e": "december harmincegyedike",
            "március 5-től": "március ötödikétől",
            "2-án": "másodikán",
            "1914–1918 között": "ezerkilencszáztizennégy és ezerkilencszáztizennyolc között",
        })

    def test_headings(self):
        self.check({"3. fejezet": "harmadik fejezet", "3. Fejezet": "harmadik Fejezet",
                    "IV. KÖTET": "negyedik KÖTET", "XIV. Lajos": "tizennegyedik Lajos"})

    def test_keeps_paragraphs_and_plain_text(self):
        self.assertEqual(spoken_numbers("Első.\n\n2 alma."), "Első.\n\nkét alma.")
        plain = "– Nincs  benne szám –\nmondta."
        self.assertEqual(spoken_numbers(plain), plain)


class MissingNormalizerTests(unittest.TestCase):
    def test_keeps_the_text_and_warns(self):
        real = builtins.__import__

        def missing(name, *args, **kwargs):
            if name == "zyphra_textnorm":
                raise ImportError(name)
            return real(name, *args, **kwargs)

        with patch("builtins.__import__", missing), self.assertLogs("src.hungarian", "WARNING"):
            self.assertEqual(spoken_numbers("2 alma"), "2 alma")


if __name__ == "__main__":
    unittest.main()
