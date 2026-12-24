from contextlib import closing
import unittest

import numpy as np

from src.audio import PAUSE, ChapterWriter
from src.subtitles import MAX_CHARS, captions, match_pauses, pieces, render, silences

RATE = 1000


def sound(seconds, rate=RATE):
    return 0.5 * np.sin(2 * np.pi * 110 * np.arange(round(seconds * rate)) / rate)


def quiet(seconds, rate=RATE):
    return np.zeros(round(seconds * rate))


class SilenceTests(unittest.TestCase):
    def test_finds_pauses_long_enough(self):
        audio = np.concatenate([quiet(0.3), sound(1), quiet(0.5), sound(0.5), quiet(0.05), sound(0.5), quiet(0.2)])
        self.assertEqual(silences(audio, RATE), [(0.0, 0.3), (1.3, 1.8), (2.85, 3.05)])

    def test_floor_is_relative_to_the_loudest_part(self):
        hum = np.full(round(0.5 * RATE), 0.005)  # 1% of the loudest frame: quiet at floor 0.02, not at 0.005.
        audio = np.concatenate([sound(1), hum, sound(1)])
        self.assertEqual(silences(audio, RATE), [(1.0, 1.5)])
        self.assertEqual(silences(audio, RATE, floor=0.005), [])
        self.assertEqual(silences(audio, RATE, shortest=0.6), [])

    def test_empty_or_silent(self):
        self.assertEqual(silences(np.zeros(0), RATE), [])
        self.assertEqual(silences(quiet(1), RATE), [(0.0, 1.0)])


class PieceTests(unittest.TestCase):
    def test_sentences(self):
        self.assertEqual(pieces("Hó esik.  Fúj a szél!\nMiért? Csend… Aztán semmi.", "sentence"),
                         ["Hó esik.", "Fúj a szél!", "Miért?", "Csend…", "Aztán semmi."])

    def test_closing_quotes_and_brackets_stay_with_their_sentence(self):
        for text, expected in [("„Hová mész?!” Aztán csend lett.", ["„Hová mész?!”", "Aztán csend lett."]),
                               ('"Go home." She left.', ['"Go home."', "She left."]),
                               ("Azt mondta: (Ez jó.) Utána ment.", ["Azt mondta: (Ez jó.)", "Utána ment."])]:
            with self.subTest(text):
                self.assertEqual(pieces(text, "sentence"), expected)

    def test_hungarian_ordinals_and_abbreviations_are_not_sentence_ends(self):
        # The TTS splitter in chaptering.py treats these the same way: a number or "dr." before a period.
        self.assertEqual(pieces("1848. március 15-én kitört a forradalom. Dr. Kovács a 3. sorban ült.", "sentence"),
                         ["1848. március 15-én kitört a forradalom.", "Dr. Kovács a 3. sorban ült."])

    def test_phrases(self):
        self.assertEqual(pieces("Forog a kerék, jönnek a korok; emlékek maradnak – legendák. Vége.", "phrase"),
                         ["Forog a kerék,", "jönnek a korok;", "emlékek maradnak –", "legendák.", "Vége."])
        self.assertEqual(pieces("Forog a kerék, jönnek a korok.", "sentence"), ["Forog a kerék, jönnek a korok."])

    def test_long_text_is_cut_at_words(self):
        text = " ".join(["szó"] * 60)
        parts = pieces(text, "sentence")
        self.assertTrue(all(len(p) <= MAX_CHARS for p in parts))
        self.assertEqual(" ".join(parts), text)
        unbroken = "a" * 200
        self.assertEqual(pieces(unbroken, "sentence"), ["a" * MAX_CHARS, "a" * MAX_CHARS, "a" * 32])
        early = "ab " + "c" * 150  # The only space is too early to make a sensible line.
        self.assertEqual([len(p) for p in pieces(early, "sentence")], [MAX_CHARS, 153 - MAX_CHARS])


class MatchPauseTests(unittest.TestCase):
    def test_pause_beats_wrong_proportions(self):
        # Characters put the edge at 3 s, but the narrator paused at 6 s.
        self.assertEqual(match_pauses([3.0], [(5.8, 6.2)], 0.0, 10.0), [6.0])

    def test_offsets_are_segment_local(self):
        self.assertEqual(match_pauses([23.0], [(5.8, 6.2)], 20.0, 30.0), [26.0])

    def test_short_breath_loses_to_sentence_pause(self):
        self.assertEqual(match_pauses([5.0], [(4.75, 4.85), (5.7, 6.3)], 0.0, 10.0), [6.0])
        self.assertEqual(match_pauses([5.0], [(4.95, 5.05), (6.2, 6.8)], 0.0, 10.0), [6.5])  # Breath right on it.
        self.assertEqual(match_pauses([5.0, 8.0], [(4.95, 5.05), (6.2, 6.8)], 0.0, 10.0), [5.0, 6.5])

    def test_pause_bonus_depends_on_its_own_length(self):
        # 6 s from the estimate in a 10 s chunk: a full sentence pause still wins, a breath does not.
        self.assertEqual(match_pauses([1.0], [(6.7, 7.3)], 0.0, 10.0), [7.0])
        self.assertEqual(match_pauses([1.0], [(6.95, 7.05)], 0.0, 10.0), [1.0])
        # Pauses longer than 0.6 s earn no more: the nearer of two long pauses wins.
        self.assertEqual(match_pauses([4.0], [(2.7, 3.3), (5.0, 7.0)], 0.0, 10.0), [3.0])

    def test_no_pauses_keeps_proportional_edges(self):
        self.assertEqual(match_pauses([2.5, 7.5], [], 0.0, 10.0), [2.5, 7.5])

    def test_edge_silence_is_not_a_pause(self):
        self.assertEqual(match_pauses([5.0], [(0.0, 0.6), (9.5, 10.0)], 0.0, 10.0), [5.0])
        self.assertEqual(match_pauses([25.0], [(0.0, 0.6), (9.5, 10.0)], 20.0, 30.0), [25.0])

    def test_far_pause_is_left_alone(self):
        self.assertEqual(match_pauses([1.0], [(8.95, 9.05)], 0.0, 10.0), [1.0])

    def test_order_is_kept(self):
        rng = np.random.default_rng(7)
        for _ in range(2000):
            length, start = rng.uniform(2, 30), rng.uniform(0, 100)
            edges = sorted(start + rng.uniform(0, length, rng.integers(1, 8)))
            cuts = np.sort(rng.uniform(0, length, 2 * rng.integers(0, 10)))
            gaps = list(zip(cuts[::2], cuts[1::2]))  # Sorted and apart, as silences() returns them.
            out = match_pauses(list(edges), gaps, start, start + length)
            self.assertEqual(len(out), len(edges))
            self.assertTrue(all(a <= b for a, b in zip(out, out[1:])), (edges, gaps, out))
            self.assertTrue(all(start <= o <= start + length for o in out))


class CaptionTests(unittest.TestCase):
    def test_pauses_and_offset(self):
        audio = np.concatenate([sound(0.8), quiet(0.5), sound(1.6)])  # "Hó esik." then a longer sentence.
        segment = dict(text="Hó esik. Fúj a szél, nagyon fúj.", start=10.0, end=12.9, silences=silences(audio, RATE))
        self.assertEqual(captions([segment], "sentence", offset=100.0),
                         [(110.0, 111.05, "Hó esik."), (111.05, 112.9, "Fúj a szél, nagyon fúj.")])

    def test_proportional_without_silences(self):
        segments = [dict(text="Egy. Kettő.", start=0.0, end=1.1), dict(text="", start=1.45, end=2.0),
                    dict(text="Három.", start=2.35, end=3.0, silences=[])]
        edge = 1.1 * 5 / 12  # Weights are len + 1: "Egy." 5 and "Kettő." 7 of 12.
        self.assertEqual(captions(segments, "sentence"), [(0.0, edge, "Egy."), (edge, 1.1, "Kettő."),
                                                          (2.35, 3.0, "Három.")])


class RenderTests(unittest.TestCase):
    CUES = [(0.0, 1.5, "Hó esik."), (3725.0004, 3727.9996, "Forog az Idő Kereke, jönnek-mennek a korok, emlékek maradnak.")]

    def test_srt(self):
        self.assertEqual(render(self.CUES, "srt"),
                         "1\n00:00:00,000 --> 00:00:01,500\nHó esik.\n\n"
                         "2\n01:02:05,000 --> 01:02:08,000\nForog az Idő Kereke, jönnek-mennek\na korok, emlékek maradnak.\n")

    def test_vtt(self):
        self.assertEqual(render(self.CUES, "vtt"),
                         "WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHó esik.\n\n"
                         "01:02:05.000 --> 01:02:08.000\nForog az Idő Kereke, jönnek-mennek\na korok, emlékek maradnak.\n")


class ChapterWriterTimingTests(unittest.TestCase):
    def test_append_reports_position_after_pause(self):
        with closing(ChapterWriter()) as writer:
            self.assertEqual(writer.append(np.full(2400, 0.1), 24000), (0.0, 0.1))
            pause = round(PAUSE * 24000)  # In frames, so the expected seconds are exact.
            self.assertEqual(writer.append(np.full(4800, 0.1), 24000),
                             ((2400 + pause) / 24000, (2400 + pause + 4800) / 24000))
            self.assertEqual(writer.frames, 2400 + pause + 4800)


if __name__ == "__main__":
    unittest.main()
