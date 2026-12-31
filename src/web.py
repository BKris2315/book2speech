"""Local audiobook studio. Run one worker to share one active narrator."""
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Event, Lock
from uuid import uuid4
from zipfile import ZipFile

from fastapi import Body, FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .audio import ChapterWriter
from .formats import get_available_formats, load_book
from .gpu import free_gpu_memory
from .narrator import Narrator
from .omni import SAMPLES
from .pipeline import convert_book_stream
from .reference import VoiceReference
from .tts_engines import CLONING, list_engine_models, list_engine_voices, studio_engine

STATIC = Path(__file__).with_name("static")
OUTPUT = Path(os.environ.get("BOOK2SPEECH_OUTPUT", "output")).expanduser()
app = FastAPI(docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
app.mount("/static", StaticFiles(directory=STATIC))
busy = Lock()
narrator = Narrator()
downloads = {}
jobs: dict[str, Event] = {}


@app.middleware("http")
async def local_requests(request, call_next):
    if request.method == "POST" and request.headers.get("X-Studio") != "1":
        return Response(status_code=403)
    return await call_next(request)


class Settings(BaseModel):
    model_config = {"protected_namespaces": ()}
    engine_name: str = "omnivoice"
    language: str = "hu"
    style_prompt: str = ""
    model_name: str | None = None
    voice: str = ""
    lang_code: str = "a"
    speed: float = Field(1, ge=0.7, le=1.3)
    steps: int = Field(32, ge=1, le=100)
    flexible_chunks: bool = True
    max_chunk_chars: int = Field(450, ge=80, le=2000)
    output_format: str = "wav"
    chapter_spec: str = ""
    pdf_pages: str = ""

    def narrator(self):
        return self.model_dump(exclude={"flexible_chunks", "max_chunk_chars", "output_format", "chapter_spec", "pdf_pages"})


@contextmanager
def exclusive():
    if not busy.acquire(blocking=False):
        raise ValueError("A narration is running. Please wait for the current segment to finish.")
    try:
        yield
    finally:
        free_gpu_memory()  # Keep only the weights between jobs.
        busy.release()


def save_book(book, folder):
    name = Path(book.filename or "").name
    if Path(name).suffix.lower() not in get_available_formats():
        raise ValueError("Unsupported book format.")
    path = Path(folder) / name
    with path.open("wb") as target:
        shutil.copyfileobj(book.file, target)
    return path


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/config")
def config():
    return dict(formats=sorted(get_available_formats()), samples=SAMPLES, engine=studio_engine(),
                voices={m["engine"]: list_engine_voices(m["engine"]) for m in list_engine_models()})


@app.post("/inspect")
def inspect_book(book: UploadFile, pages: str = Form("")):
    try:
        with TemporaryDirectory() as tmp:
            doc = load_book(save_book(book, tmp), pdf_pages=pages)
            if not doc.chapters:
                raise ValueError("No readable text found.")
            return dict(title=doc.title, page_count=doc.page_count, page_kind=doc.page_kind,
                        chapters=[dict(index=c.index, title=c.title,
                        words=len(c.text.split())) for c in doc.chapters])
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


def uploaded_reference(settings, sample, ref_text):
    if sample is None:
        if ref_text:
            raise ValueError("A transcript requires a recording.")
        return None
    if settings.engine_name not in CLONING or (settings.style_prompt.strip() and settings.engine_name != "zonos"):
        raise ValueError("Select OmniVoice or ZONOS and disable voice design when using a sample.")
    return VoiceReference.read(sample.file, ref_text)


@app.post("/preview/reference")
def reference_preview(sample: UploadFile, options: str = Form(...), text: str = Form(...),
                      ref_text: str = Form("")):
    try:
        settings = Settings(**json.loads(options))
        reference = uploaded_reference(settings, sample, ref_text)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return make_preview(settings, text, reference)


@app.post("/preview")
def preview(settings: Settings, text: str = Body(...)):
    return make_preview(settings, text)


def make_preview(settings, text, reference=None):
    try:
        if not 1 <= len(text.strip()) <= 500:
            raise ValueError("Enter 1–500 characters to preview.")
        with exclusive(), TemporaryDirectory() as tmp, closing(ChapterWriter()) as writer:
            writer.append(*narrator(reference=reference, **settings.narrator()).synthesize(text))
            path = Path(tmp) / "preview.wav"
            writer.export(path)
            return Response(path.read_bytes(), media_type="audio/wav")
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


def download_url(path):
    token = uuid4().hex
    downloads[token] = path
    return "/download/" + token


@app.get("/download/{token}")
def download(token: str):
    path = downloads.get(token)
    if not path or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=path.name)


@app.post("/stop/{job}")
def stop(job: str):
    event = jobs.get(job)
    if event:
        event.set()
    return {"stopping": bool(event)}


def render(path, settings, tmp, reference=None):
    job = uuid4().hex
    cancelled = jobs[job] = Event()
    try:
        with exclusive(), closing(convert_book_stream(
            input_path=path, output_root=OUTPUT / uuid4().hex[:12],
            engine_factory=narrator, reference=reference, **settings.model_dump()
        )) as events:
            yield json.dumps(dict(type="job", job=job)) + "\n"
            for event in events:
                if cancelled.is_set():
                    yield json.dumps(dict(type="stopped")) + "\n"
                    break
                if event["type"] == "start":
                    folder = Path(event["output_dir"])
                elif event["type"] == "chapter_done":
                    event["url"] = download_url(folder / event["file"])
                elif event["type"] == "complete":
                    manifest = folder / "manifest.json"
                    archive = folder.with_suffix(".zip")
                    with ZipFile(archive, "w", allowZip64=True) as bundle:
                        for item in folder.iterdir():
                            bundle.write(item, item.name)
                    event.update(url=download_url(archive), manifest=download_url(manifest))
                yield json.dumps(event) + "\n"
    except Exception as exc:
        yield json.dumps(dict(type="error", message=str(exc))) + "\n"
    finally:
        jobs.pop(job, None)
        tmp.cleanup()


@app.post("/render")
def start_render(book: UploadFile, options: str = Form(...), sample: UploadFile | None = None,
                 ref_text: str = Form("")):
    tmp = TemporaryDirectory()
    try:
        path = save_book(book, tmp.name)
        settings = Settings(**json.loads(options))
        reference = uploaded_reference(settings, sample, ref_text)
    except Exception as exc:
        tmp.cleanup()
        raise HTTPException(400, str(exc)) from exc
    return StreamingResponse(render(path, settings, tmp, reference), media_type="application/x-ndjson")


def main():
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8200)


if __name__ == "__main__":
    main()
