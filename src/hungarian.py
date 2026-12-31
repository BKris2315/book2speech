"""Hungarian numbers as words, for speech models that misread digits.

zyphra-textnorm does most of the work. The fixes here run first and cover what it gets wrong,
such as "3,5 óra", "10.000", "25%-a", "100-an", "3-adik", "október 23-i" and "3. Fejezet".
"""
import logging
import re

BEFORE = r"(?<![\w.,:/\-–])"
SUFFIX = r"-([a-záéíóöőúüű]+)\b"
MONTHS = "január|február|március|április|május|június|július|augusztus|szeptember|október|november|december"
HEADINGS = "fejezet|rész|kötet|könyv|felvonás|jelenet"


def spoken_numbers(text: str) -> str:
    if not re.search(r"\d|\b[IVXLCDM]+\.", text):
        return text
    try:
        from zyphra_textnorm import normalize
    except ImportError:
        logging.getLogger(__name__).warning(
            "Hungarian numbers stay as digits and may be misread. Install zyphra-textnorm to fix this.")
        return text

    def say(part):
        return normalize(part, "hu").strip()

    def ordinal(number):
        return say(f"{number}. fejezet").removesuffix(" fejezet")

    def with_suffix(number, suffix):
        if ending := re.fullmatch(r"[aeoö]dik(.*)", suffix):
            return ordinal(number) + ending[1]
        if suffix in {"án", "én", "jén"} and 1 <= int(number) <= 31:  # A day of the month.
            return say(f"március {number}-{suffix}").removeprefix("március ")
        spoken = say(f"{number}-{suffix}")
        if spoken.endswith(" " + suffix):
            spoken = spoken.removesuffix(" " + suffix) + suffix
        for regular, irregular in (("ezeren", "ezren"), ("héten", "heten"), ("hároman", "hárman")):
            spoken = re.sub(regular + "$", irregular, spoken)
        return spoken

    def day(match):
        year, month, number, suffix = match.groups()
        spoken = "else" if number == "1" else ordinal(number)
        if number == "1":
            suffix = "jei" if suffix.endswith("i") else "je"
        return f"{say(year) + ' ' if year else ''}{month} {spoken}{suffix}"

    def heading(match):
        first, last, word = match.groups()
        return f"{ordinal(first) + '-' if first else ''}{ordinal(last)}{word}"

    def decimal(match):
        number, suffix, following = match.groups()
        spoken = say(number)
        if suffix:
            if suffix in {"as", "es", "os", "ös"}:
                suffix = "as" if spoken.endswith("század") else "es"
            return spoken + suffix
        # Before most words the comma is taken for a list: "három, öt óra".
        return spoken + following if "," in say(number + following) else match[0]

    def fix(part):
        part = re.sub(r"(?<![\d.,])\d{1,3}(?:\.\d{3})+(?!\.?\d)", lambda m: m[0].replace(".", ""), part)
        part = re.sub(r"(?<![\d.,])\d{1,3}(?:\s\d{3})+(?=-[^\W\d])", lambda m: re.sub(r"\s", "", m[0]), part)
        part = re.sub(rf"\b(?:(\d+)\s?[-–]\s?)?(\d+|[IVXLCDM]+)\.(\s+(?i:{HEADINGS})\b)", heading, part)
        part = re.sub(r"(?<=\d)\s?%" + SUFFIX, r" százalék\1", part)
        part = re.sub(r"(\d+)\s?[-–]\s?(\d+)(?=\s+között\b)", r"\1 és \2", part)
        part = re.sub(rf"(?:\b(\d{{4}})\.\s+)?\b((?i:{MONTHS}))\s+(\d\d?)-(jei|je|[ae]?i|[ae])\b", day, part)
        part = re.sub(rf"(?<![\d.,])(\d+,\d+)(?![\d,]\d?)(?:{SUFFIX}|(\s+\w+|))", decimal, part)
        part = re.sub(BEFORE + r"(\d+)[-–](\d+)" + SUFFIX,
                      lambda m: f"{say(m[1])}-{with_suffix(m[2], m[3])}", part)
        # The day in "március 5-ig" needs its month, so a suffix that already works is left in place.
        part = re.sub(BEFORE + r"(\d+)" + SUFFIX, lambda m: m[0] if " " not in say(m[0]) and
                      not m[2].endswith("en") else with_suffix(m[1], m[2]), part)
        return re.sub("kettő egész", "két egész", normalize(part, "hu"))

    # The normalizer joins lines, which would lose the pause between paragraphs.
    return "".join(part if not part.strip() else fix(part) for part in re.split(r"(\n\s*\n)", text))
