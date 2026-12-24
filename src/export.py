"""Output formats, quality and audiobook packaging. Everything except plain WAV goes through ffmpeg."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave


@dataclass(frozen=True)
class Format:
    label: str
    suffix: str
    codec: tuple[str, ...]
    bitrates: tuple[int, ...] = ()  # kbit/s choices; empty for lossless formats
    default: int | None = None
    cover: bool = False  # Can embed cover art.
    book_only: bool = False  # Only makes sense as one file with chapter marks.


FORMATS = {
    "wav": Format("WAV", ".wav", ("-c:a", "pcm_s16le")),
    "flac": Format("FLAC", ".flac", ("-c:a", "flac"), cover=True),
    # Narration is 24 kHz mono: MP3 tops out at 160 kbit/s and AAC near 110 there, so higher choices would be empty promises.
    "mp3": Format("MP3", ".mp3", ("-c:a", "libmp3lame"), (64, 96, 128, 160), 128, cover=True),
    "opus": Format("Opus", ".opus", ("-c:a", "libopus"), (24, 32, 48, 64, 96), 48),
    "m4b": Format("M4B", ".m4b", ("-c:a", "aac"), (48, 64, 96), 96, cover=True, book_only=True),
}
LAYOUTS = ("chapters", "book", "both")
# Common audiobook delivery target: even loudness at -18 LUFS, true peaks at or below -3 dB.
LOUDNESS = "loudnorm=I=-18:TP=-3:LRA=11"


def needs_ffmpeg(fmt: str, master: bool) -> bool:
    return fmt != "wav" or master


def wav_info(path: Path) -> tuple[int, int]:
    with wave.open(str(path)) as stream:
        return stream.getframerate(), stream.getnframes()


def encode(source: Path, target: Path, fmt: str = "wav", bitrate: int | None = None, *, master: bool = False,
           tags: dict[str, str] | None = None, chapters=(), cover: bytes | None = None) -> None:
    """Encode a 16-bit WAV into target. chapters: (title, start_ms, end_ms) marks."""
    spec = FORMATS[fmt]
    if not needs_ffmpeg(fmt, master) and not ((tags or chapters) and shutil.which("ffmpeg")):
        shutil.copyfile(source, target)  # Plain WAV: tags only when ffmpeg is there to write them.
        return
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"Install ffmpeg to export {spec.label} or to master loudness. Plain WAV works without it.")
    with TemporaryDirectory(dir=target.parent) as tmp:
        command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source)]
        maps = ["-map", "0:a"]
        if tags or chapters:
            meta = Path(tmp) / "metadata.txt"
            meta.write_text(ffmetadata(tags or {}, chapters), encoding="utf-8")
            command += ["-i", str(meta)]
            maps += ["-map_metadata", "1", "-map_chapters", "1"]
        if cover and spec.cover:
            image = Path(tmp) / "cover"
            image.write_bytes(cover)
            command += ["-i", str(image)]
            maps += ["-map", f"{1 + bool(tags or chapters)}:v", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
        if master:
            # loudnorm works at 192 kHz internally; return to the narration's own rate.
            maps += ["-af", LOUDNESS, "-ar", str(wav_info(source)[0])]
        maps += list(spec.codec)
        if spec.bitrates:
            maps += ["-b:a", f"{bitrate or spec.default}k"]
        result = Path(tmp) / ("result" + spec.suffix)
        done = subprocess.run(command + maps + [str(result)], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"ffmpeg could not write {target.name}: {done.stderr.strip()[-400:]}")
        result.replace(target)


def ffmetadata(tags: dict[str, str], chapters) -> str:
    def escape(value):
        for char in "\\=;#\n":
            value = value.replace(char, "\\" + char)
        return value

    lines = [";FFMETADATA1"] + [f"{key}={escape(str(value))}" for key, value in tags.items() if value]
    for title, start, end in chapters:
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={end}", f"title={escape(title)}"]
    return "\n".join(lines) + "\n"


def merge(parts: list[tuple[str, Path]], target: Path, gap: float) -> list[tuple[str, int, int]]:
    """Join chapter WAVs with gap seconds of silence between them. Returns chapter marks in ms;
    each gap belongs to the chapter before it, so a jump to a chapter lands on speech."""
    starts, written, rate = [], 0, None
    with wave.open(str(target), "wb") as out:
        for position, (title, path) in enumerate(parts):
            with wave.open(str(path)) as part:
                if rate is None:
                    rate = part.getframerate()
                    out.setparams((1, 2, rate, 0, "NONE", ""))
                elif part.getframerate() != rate:
                    raise ValueError("Chapters have different sample rates; render them with one engine.")
                if position:
                    silence = int(rate * gap)
                    out.writeframesraw(bytes(silence * 2))
                    written += silence
                starts.append(written * 1000 // rate)
                while block := part.readframes(rate * 30):
                    out.writeframesraw(block)
                written += part.getnframes()
    ends = starts[1:] + [written * 1000 // rate] if starts else []
    return [(title, start, end) for (title, _), start, end in zip(parts, starts, ends)]
