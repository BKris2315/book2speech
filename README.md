# Book2Speech

Turn a book into chapter audio on your computer. The local studio defaults to Hungarian when you install [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) selected. The CLI defaults to OmniVoice and English.

![Book2Speech desktop studio](docs/desktop.png)

[Dark theme](docs/desktop-dark.png) · [Web studio](docs/web.png)

## Install on Windows or Linux

Use Python 3.11 in a fresh virtual environment. From the repository root, run `python -m venv .venv` and activate the environment.

| Platform | Activation |
| --- | --- |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| Linux Bash | `source .venv/bin/activate` |

Upgrade pip with `python -m pip install -U pip`. The OmniVoice profile pins PyTorch and torchaudio to 2.8.0. For NVIDIA acceleration, install matching CUDA builds of that pair first, following the [OmniVoice model card](https://huggingface.co/k2-fsa/OmniVoice#usage).

Choose one installation profile. Both include the desktop and web apps. The first preview or conversion downloads model weights.

| Profile | Command |
| --- | --- |
| OmniVoice with Hungarian | `python -m pip install -r requirements.txt` |
| Kokoro for English | `python -m pip install -r requirements-kokoro.txt` |

The package dependencies and engine extras live in `pyproject.toml`. To add a single interface to an existing engine environment, run `python -m pip install -e ".[desktop]"` or `python -m pip install -e ".[web]"`. Run `python -m pip check` to check the installed environment.

## Start the desktop app

Run `book2speech-gui` or `python -m src.desktop`. To open a file directly, use `book2speech-gui regeny.epub`. The Qt window runs without a browser or local server. On Windows, create a shortcut to `.venv\Scripts\book2speech-gui.exe`. On Linux, run `python install_linux_shortcut.py` from the activated environment to add Book2Speech to your application menu.

Use the theme switch in the top right to change between warm paper and charcoal. The desktop and web apps remember the choice independently. With just the Kokoro profile installed, both interfaces open with Kokoro selected.

1. Drop a UTF-8 TXT, DOCX, EPUB or text-based PDF into **Book**. For AZW, AZW3 or MOBI, install Calibre with `ebook-convert` on your PATH. MOBI can also use `pip install -e ".[mobi]"`.
2. Check the detected chapters and word counts. Page ranges such as `1-10,15` refer to PDF pages or virtual pages of 1,800 characters for other formats. Click **Apply** to update the range and reset the chapter selection.
3. Preview the narrator. Try a short sentence from the book containing Hungarian names, long vowels and dialogue. The preview textbox only changes the audition passage.
4. Choose WAV or MP3 (requires FFmpeg on PATH). Click **Create audiobook**. Use the player at the bottom to switch between previews and completed chapters. Stop takes effect between model calls.
5. Click **Open folder** for the chapter files and JSON manifest. Each run gets a separate folder under `~/Book2Speech` by default. Change it with **Browse** or set `BOOK2SPEECH_OUTPUT` before launch.

## Optional web interface

Run `book2speech-web` and open [the studio](http://127.0.0.1:8200). It binds to loopback, handles one narration at a time and offers a ZIP download of completed books.

Web jobs use `output/<job>/<title>/`. Set `BOOK2SPEECH_OUTPUT` before launch to choose a different root. Download links last until server restart. Files stay on disk. Allow space for temporary uncompressed chapter audio and the final ZIP.

## Sentence boundaries

The desktop and web studios default to a 450-character target. Book2Speech picks the nearest sentence ending and keeps trailing quotation marks or brackets with the text. It can go up to 20% past the target, so a sentence ending at character 462 can win over one ending at 390. At 450 the upper limit is 540. Clear **Allow up to 20% extra** to enforce the exact limit.

In the CLI, `--max-chars` is a hard limit by default. Add `--flexible-chunks` for the same behavior as the studios. The splitter skips common Hungarian and English abbreviations and decimal points. When a sentence is too long it tries clause breaks, then whitespace, then a hard split for unbroken text. These rules are heuristics and can miss unusual punctuation.

## Use a voice recording

Select **OmniVoice** or **ZONOS**, then **Voice source → Clone from sample** in either studio. [Desktop controls](docs/voice-cloning.png)

1. Choose a WAV, FLAC or MP3 clip of one speaker whose voice you have permission to use. Aim for 3–10 seconds of clear speech without music or background voices. The app accepts 1–20 seconds, mono or stereo, up to 16 MiB.
2. Enter the exact words in **Transcript**. This saves an extra model download. Leaving it blank lets OmniVoice run local Whisper transcription on the CPU to conserve GPU memory.
3. Choose the book language, preview a few lines, then create the audiobook. The preview text is what the narrator will read, separate from the recording transcript.

```bash
book2speech regeny.epub --language hu --ref-audio narrator.wav \
  --ref-text "A folyó fölött kigyúltak az első csillagok." \
  --max-chars 450 --flexible-chunks --chapters 1
```

Replace the example transcript with the words actually spoken. Use either a recording or `--style`. The app prepares the voice once for the book. The local studio can reuse it between preview and export when the sample, transcript and voice settings match. The manifest records `reference` as the voice. The recording and transcript stay out of the export folder and ZIP.

## Hungarian narration

```bash
book2speech regeny.epub --language hu --style "female, middle-aged, low pitch" \
  --steps 16 --speed 1.0 --max-chars 450 --chapters 1 --format wav
```

Try 16 steps for a quick pass and 32 for the standard setting. Compare a short chapter on your hardware. The manifest records audio duration and rendering time in seconds per chapter, excluding initial model loading. Shorter chunks reduce the wait between progress updates. The exporter inserts a 350 ms pause between chunks and normalizes each chapter as a whole.

[OmniVoice voice design](https://github.com/k2-fsa/OmniVoice) takes comma-separated attributes. Examples include `male, moderate pitch` and `female, whisper`. Inline cues such as `[laughter]` belong in the source text. Free-form emotion instructions are not supported by this adapter.

In voice design mode, Book2Speech generates a short reference in the chosen language and reuses its voice prompt throughout the book. The studio keeps the last narrator for a preview and conversion with matching settings. A new process or a change of voice settings can produce a different speaker. For languages outside the four studio choices, use an OmniVoice language code with `--language`. The first excerpt then supplies the reference text.

Hungarian headings such as `Első fejezet`, `II. FEJEZET` and `3. fejezet` are detected in plain text and extracted PDF text. EPUB uses spine order and DOCX uses heading styles.

## Other engines

Install the extra you need, for example `python -m pip install -e ".[kokoro]"`. Restart the studio after installing an engine. Use separate environments for conflicting dependencies, especially Parler and OmniVoice. The engine menu lists adapters even when their dependencies are absent.

| Extra | CLI engine | Controls |
| --- | --- | --- |
| omnivoice | omnivoice | Language, voice design or cloning, speed, diffusion steps |
| kokoro | kokoro | Speaker ID and language code, e.g. `--voice af_heart --lang-code a` |
| xtts | xtts | Speaker and language, e.g. `--voice "Ana Florence" --language hu` |
| parler | parler | Free-form description via `--style` |
| zonos | zonos | Speaker or cloning, language, speed and, with a server, voice controls, e.g. `--voice Rupert --language hu` or `--ref-audio narrator.wav` |
| supertonic | supertonic | Speaker, speed and language (31 with Supertonic 3), e.g. `--voice M1 --language hu` |
| hf | moss, f5 | Experimental Transformers pipeline adapters. Supply a compatible model with `--model`. Native MOSS and F5 checkpoints may require separate runtimes. |

[ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) reads Hungarian at 44.1 kHz and peaked at 2.8 GB of GPU memory in our test. Its weights are Apache 2.0. It works with saved voices and needs no transcript. It is not in a Transformers release yet, so the `zonos` extra installs the current development version from GitHub, which also works with OmniVoice. To update it later, run `python -m pip install --upgrade --force-reinstall --no-deps git+https://github.com/huggingface/transformers`. The first use downloads about 7.5 GB, most of it the audio codec, and cloning a new recording takes about 15 seconds on the CPU. [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) runs on the CPU and has built-in voices only.

Both read Hungarian numbers, dates and percentages as words: `1956-ban` becomes *ezerkilencszázötvenhatban*. Plain Roman numerals and codes such as `A/4-es` can still go wrong.

### ZONOS server

[Zyphra's own server](https://github.com/Zyphra/ZONOS3-Mini) runs the same model with more features: voice controls, and a guard against skipped or repeated words in the languages you start it with. Pass its address as the model:

```bash
book2speech book.pdf --engine zonos --model http://127.0.0.1:1919 --language hu \
  --ref-audio narrator.wav --style "raspy=3, deep=2, calm=3"
```

In the studios, enter the address in **Model override** and the controls in **Voice controls**. Everything also works without controls. To build the C++ server you need CMake, a C++ compiler, [Rust](https://rustup.rs) and, for an NVIDIA card, the CUDA toolkit:

```bash
git clone https://github.com/Zyphra/ZONOS3-Mini && cd ZONOS3-Mini
git submodule update --init servers/ggml/ggml third_party/zyphra-textnorm
cd servers/ggml
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j   # drop GGML_CUDA for the CPU
hf download Zyphra/ZONOS3-Mini --include "gguf/*" --exclude "gguf/*edit*" --local-dir .
H=../../assets/laci_heads
./build/zonos3-server gguf/backbone-ptq.gguf --port 1919 --tts-default-voices-dir ../../assets/default_voices \
  --laci-heads hu=$H/zonos3_mini_heads_hu.json --laci-heads en_us=$H/zonos3_mini_heads.json
```

If the server needs a token, set `ZONOS3_ACCESS_TOKEN` for Book2Speech too. We tested the CPU build; the CUDA build is untested here.

```bash
book2speech --list-models
book2speech --engine kokoro --list-voices
book2speech book.pdf --engine kokoro --pages 3-10 --output ./audiobooks --format mp3
python -m src --help
```

The CLI writes to `<output>/<title>/`. Use a separate output root to keep different takes of the same book.

## Development

```bash
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
python -m src.web
```

Tests use silent arrays and a mock model. They exercise the adapter, chapter selection, export, interruptions and web requests without downloading weights. For a listening check, run the Hungarian example with a short book and compare the preview with later chapters.
