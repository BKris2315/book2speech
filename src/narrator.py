"""One reusable narrator for a studio that runs one model call at a time."""
from hashlib import sha256

from .gpu import free_gpu_memory
from .omni import MODEL, load_model
from .tts_engines import create_engine


class Narrator:
    def __init__(self):
        self.key = None
        self.engine = None

    def __call__(self, engine_name, **options):
        if engine_name == "omnivoice":
            options["model_name"] = options.get("model_name") or MODEL
        reference = options.pop("reference", None)
        # Repeated uploads have different filenames. Match their contents instead.
        identity = None
        if reference:
            identity = sha256(reference.data).digest(), reference.transcript
        key = (engine_name, options, identity)
        if self.key != key:
            if self.key and (engine_name != "omnivoice" or
                             self.key[1].get("model_name") != options.get("model_name")):
                load_model.cache_clear()
            self.engine = self.key = None
            free_gpu_memory()  # Before the next model loads, not after.
            self.engine = create_engine(engine_name, reference=reference, **options)
            self.key = key
        return self.engine
