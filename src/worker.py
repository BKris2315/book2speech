"""Narration jobs for the desktop studio, run in a child process.

A model call cannot be interrupted from Python, so Stop kills the process instead.
The process lives across jobs, which keeps the loaded narrator warm between previews.
"""
from contextlib import closing
import json
import multiprocessing
import os

from .audio import ChapterWriter
from .gpu import free_gpu_memory
from .pipeline import convert_book_stream
from .reference import VoiceReference
from .voices import write_wav


def with_reference(options):
    options = options.copy()
    if "reference_path" in options:
        path = options.pop("reference_path")
        if not path:
            raise ValueError("Choose a voice sample first.")
        options["reference"] = VoiceReference.from_path(path, options.pop("ref_text"))
    return options


def preview(narrator, options, text, path):
    engine = narrator(**with_reference(options))
    with closing(ChapterWriter()) as writer:
        writer.append(*engine.synthesize(text))
        writer.export(path)
    event = dict(type="preview", path=path)
    sample = getattr(engine, "voice_sample", None)
    if isinstance(sample, tuple):  # Offer the clip behind this voice, to save it in the library.
        audio, rate, transcript = sample
        clip = path.with_name(path.stem + "-voice.wav")
        write_wav(clip, audio, rate)
        event.update(voice_clip=clip, voice_text=transcript)
    yield event


def render(narrator, book, root, options):
    yield from convert_book_stream(book, root, engine_factory=narrator, **with_reference(options))


def serve(conn):
    # Set before CUDA starts. Lets freed blocks merge, so a long-lived narrator does not
    # fragment GPU memory until a new voice no longer fits.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from .narrator import Narrator

    narrator = Narrator()
    while True:
        try:
            work, args = conn.recv()
        except EOFError:
            return
        try:
            with closing(work(narrator, *args)) as events:
                for event in events:
                    conn.send(event)
        except Exception as exc:
            conn.send({"type": "error", "message": str(exc) or type(exc).__name__})
        free_gpu_memory()  # Keep only the weights between jobs.
        conn.send(None)


class Worker:
    def __init__(self):
        self.process = self.conn = self.engine = None
        self.killed = False

    def run(self, engine, work, *args):
        """Run work(narrator, *args) in the child process and yield its events.
        A new engine gets a new process: CUDA keeps each engine's libraries loaded
        (hundreds of MB) until the process exits."""
        if self.killed or engine != self.engine or not (self.process and self.process.is_alive()):
            self.stop()
            self.engine = engine
            context = multiprocessing.get_context("spawn")
            self.conn, child = context.Pipe()
            process = context.Process(target=serve, args=(child,), daemon=True)
            process.start()
            self.process = process  # Only once started, so kill() from another thread never sees it unstarted.
            child.close()
        self.conn.send((work, args))
        finished = False
        try:
            while True:
                try:
                    event = self.conn.recv()
                except EOFError:
                    raise RuntimeError("The narrator process ended unexpectedly.") from None
                if event is None:
                    finished = True
                    return
                yield event
        finally:
            if not finished:  # Abandoned mid-job: its remaining events must not reach the next job.
                self.kill()

    def kill(self):
        """End the job at once, even in a model call. Safe while another thread waits in run():
        it only signals, and the next run() reaps the process and starts a new one."""
        if self.process:
            self.killed = True
            self.process.kill()

    def stop(self):
        """Kill and reap the process. Call it only from the thread that calls run()."""
        self.kill()
        if self.process:
            self.process.join()
            self.conn.close()
        self.process = self.conn = self.engine = None
        self.killed = False


def download(narrator, repo, files):
    """Fetch a model into the Hugging Face cache and report progress. Stop kills the process;
    the next download continues from the part already fetched."""
    from fnmatch import fnmatch
    from threading import Thread

    from huggingface_hub import HfApi, snapshot_download

    from .catalog import file_list, repo_folder

    siblings = HfApi().model_info(repo, files_metadata=True).siblings or []
    wanted = [s for s in siblings if files is None or any(fnmatch(s.rfilename, f) for f in files)]
    total = sum(s.size or 0 for s in wanted)
    if files is None:
        file_list(repo).parent.mkdir(parents=True, exist_ok=True)
        file_list(repo).write_text(json.dumps([s.rfilename for s in wanted]), encoding="utf-8")
    blobs = repo_folder(repo) / "blobs"
    failure = []

    def fetch():
        try:
            snapshot_download(repo, allow_patterns=list(files) if files else None)
        except Exception as exc:
            failure.append(exc)

    thread = Thread(target=fetch, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.5)
        done = sum(p.stat().st_size for p in blobs.glob("*") if p.is_file()) if blobs.is_dir() else 0
        yield dict(type="download", repo=repo, done=min(done, total), total=total)
    if failure:
        raise failure[0]
    yield dict(type="downloaded", repo=repo, total=total)
