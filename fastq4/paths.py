"""Where fastink keeps the prepared model folders and what it writes outside the inference loop.

    home()          FASTINK_HOME; else the repository root when fastq4 runs from a checkout (the folder holding
                    pyproject.toml next to fastq4/); else ~/.fastink (an installed package)
    models()        FASTINK_MODELS; else home()/models
    model(name)     models()/name, e.g. model("qwen4-ext-il"), the folder the server loads by default
    sibling(m, n)   the prepared folder n beside the model folder m when it is there, else model(n): the MTP head
                    (qwen4-mtp) and the repacked experts (qwen4-ext-il-experts) go with the --model folder
    cache()         home()/cache: prompt checkpoints (fastq4/prefix_store.py, FASTQ4_CKPT_DIR overrides) and, for an
                    installed package, the compiled C helpers (fastq4/native.py)

A checkout therefore keeps using <repository>/models and <repository>/cache as before. Nothing here creates a folder.
"""
import os

PKG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG)
CHECKOUT = os.path.isfile(os.path.join(ROOT, "pyproject.toml"))
MANIFEST = os.path.join(PKG, "qwen4_manifest.json")
DEFAULT_MODEL = "qwen4-ext-il"
HEAD = "qwen4-mtp"
EXPERTS = "qwen4-ext-il-experts"


def home():
    h = os.environ.get("FASTINK_HOME")
    if h:
        return os.path.abspath(os.path.expanduser(h))
    return ROOT if CHECKOUT else os.path.join(os.path.expanduser("~"), ".fastink")


def models():
    m = os.environ.get("FASTINK_MODELS")
    return os.path.abspath(os.path.expanduser(m)) if m else os.path.join(home(), "models")


def model(name=DEFAULT_MODEL):
    return os.path.join(models(), name)


def sibling(model_path, name):
    if model_path:
        p = os.path.join(os.path.dirname(os.path.abspath(os.path.normpath(model_path))), name)
        if os.path.isdir(p):
            return p
    return model(name)


def cache(*parts):
    return os.path.join(home(), "cache", *parts)


def require(path, marker, what):
    """path, if path/marker exists; else FileNotFoundError naming the folder and the preparation command."""
    if not os.path.exists(os.path.join(path, marker)):
        alt = " (or scripts/prepare_qwen4.py all)" if CHECKOUT else ""
        raise FileNotFoundError(f"{what} not found ({path} has no {marker}). Prepare the model folders with "
                                f"`fastink prepare all`{alt}; they go to {models()} "
                                f"(FASTINK_MODELS or FASTINK_HOME to change it)")
    return path


def local(arg, what="Model folder"):
    """A --model style argument as a local folder: an existing path (made absolute), else a bare name in models()
    ("qwen4-ext-il"); FileNotFoundError naming the paths tried otherwise. Never handed to the Hugging Face Hub, which
    mlx-vlm's loader asks for any string that is not an existing folder (issue #2)."""
    p = os.path.abspath(os.path.expanduser(arg))
    if os.path.isdir(p):
        return p
    tried = [p]
    if os.sep not in os.path.normpath(arg) and not os.path.isabs(arg):
        q = model(arg)
        if os.path.isdir(q):
            return q
        tried.append(q)
    raise FileNotFoundError(f"{what} not found ({' or '.join(tried)}). Prepare the model folders with "
                            f"`fastink prepare all`; they go to {models()} "
                            f"(FASTINK_MODELS or FASTINK_HOME to change it)")
