"""Packaging tests: where the folders resolve, the command line without mlx, the packaged manifest, the C helpers'
build cache. No model or GPU.

    python3 -m unittest discover -s tests -v          (from the repository root, Python 3.12 environment)
"""
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fastq4 import native, paths  # noqa: E402

ENV = ("FASTINK_HOME", "FASTINK_MODELS")


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        patcher = mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k not in ENV}, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def mkdir(self, *parts):
        p = os.path.join(self.tmp, *parts)
        os.makedirs(p)
        return p


class Paths(Env):
    def test_checkout_defaults(self):
        self.assertTrue(paths.CHECKOUT)
        self.assertEqual(paths.home(), ROOT)
        self.assertEqual(paths.models(), os.path.join(ROOT, "models"))
        self.assertEqual(paths.model(), os.path.join(ROOT, "models", "qwen4-ext-il"))

    def test_installed_defaults(self):
        os.environ["HOME"] = self.tmp
        with mock.patch.object(paths, "CHECKOUT", False):
            self.assertEqual(paths.home(), os.path.join(self.tmp, ".fastink"))
            self.assertEqual(paths.models(), os.path.join(self.tmp, ".fastink", "models"))
            self.assertEqual(paths.cache("native"), os.path.join(self.tmp, ".fastink", "cache", "native"))

    def test_env_overrides(self):
        os.environ["FASTINK_HOME"] = os.path.join(self.tmp, "h")
        self.assertEqual(paths.models(), os.path.join(self.tmp, "h", "models"))
        self.assertEqual(paths.cache("qwen4"), os.path.join(self.tmp, "h", "cache", "qwen4"))
        os.environ["FASTINK_MODELS"] = os.path.join(self.tmp, "m")
        self.assertEqual(paths.model("x"), os.path.join(self.tmp, "m", "x"))
        self.assertEqual(paths.cache(), os.path.join(self.tmp, "h", "cache"))   # FASTINK_MODELS moves models only

    def test_sibling(self):
        """The head and the experts go with the --model folder (issue #1), else the models folder's."""
        os.environ["FASTINK_MODELS"] = self.mkdir("models")
        elsewhere = self.mkdir("disk", "il")
        head = self.mkdir("disk", "qwen4-mtp")
        self.assertEqual(paths.sibling(elsewhere, "qwen4-mtp"), head)
        self.assertEqual(paths.sibling(elsewhere + "/", "qwen4-mtp"), head)
        self.assertEqual(paths.sibling(elsewhere, "qwen4-ext-il-experts"),
                         os.path.join(self.tmp, "models", "qwen4-ext-il-experts"))
        self.assertEqual(paths.sibling(None, "qwen4-mtp"), os.path.join(self.tmp, "models", "qwen4-mtp"))

    def test_local(self):
        """A --model argument is an existing folder or a name in the models folder, never a Hub id (issue #2)."""
        os.environ["FASTINK_MODELS"] = self.mkdir("models")
        named = self.mkdir("models", "qwen4-ext-il")
        other = self.mkdir("other")
        self.assertEqual(paths.local(other), other)
        self.assertEqual(paths.local("qwen4-ext-il"), named)
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.tmp)
        self.assertEqual(paths.local("other"), other)                 # a relative folder wins over a name
        for missing in ("models/nope", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", os.path.join(self.tmp, "nope")):
            with self.assertRaises(FileNotFoundError) as cm:
                paths.local(missing)
            self.assertIn("fastink prepare all", str(cm.exception))
        with self.assertRaises(FileNotFoundError) as cm:
            paths.local("nope")
        self.assertIn(os.path.join(self.tmp, "models", "nope"), str(cm.exception))

    def test_require(self):
        d = self.mkdir("m")
        with self.assertRaises(FileNotFoundError) as cm:
            paths.require(d, "config.json", "Model")
        self.assertTrue(str(cm.exception).startswith(f"Model not found ({d} has no config.json)"))
        self.assertIn("fastink prepare all", str(cm.exception))
        open(os.path.join(d, "config.json"), "w").close()
        self.assertEqual(paths.require(d, "config.json", "Model"), d)

    def test_verify_without_models(self):
        """`fastink prepare verify` with no models folder: one line naming it, exit 1."""
        from fastq4 import prepare
        os.environ["FASTINK_MODELS"] = os.path.join(self.tmp, "none")
        with mock.patch("builtins.print") as out:
            self.assertEqual(prepare.verify(), 1)
        self.assertEqual(out.call_count, 1)
        self.assertIn(os.path.join(self.tmp, "none"), out.call_args[0][0])


class Cli(unittest.TestCase):
    def run_py(self, code):
        env = dict(os.environ, PYTHONPATH=ROOT)
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)

    def test_version_without_mlx(self):
        r = self.run_py("import sys; from fastink import cli; rc = cli.main(['--version']); "
                        "heavy = sorted(m for m in ('mlx', 'mlx_vlm', 'transformers', 'numpy') if m in sys.modules); "
                        "print(rc, heavy)")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertRegex(r.stdout, r"^fastink \S+\n0 \[\]\n$")

    def test_prepare_module_without_mlx(self):
        r = self.run_py("import sys; from fastq4 import prepare; "
                        "print(sorted(m for m in ('mlx', 'mlx_vlm', 'transformers') if m in sys.modules))")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout, "[]\n")

    def test_usage_and_unknown(self):
        from fastink import cli
        with mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            self.assertEqual(cli.main([]), 2)
            self.assertEqual(cli.main(["--help"]), 0)
            self.assertEqual(cli.main(["nope"]), 2)

    def test_launcher(self):
        r = subprocess.run([os.path.join(ROOT, "bin", "fastink"), "--version"], capture_output=True, text=True,
                           env=dict(os.environ, FASTINK_PYTHON=sys.executable))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(r.stdout.startswith("fastink "))


class Manifest(unittest.TestCase):
    def test_packaged_manifest(self):
        """The manifest ships inside fastq4 and the per-step sizes the disk check uses add up."""
        from fastq4 import prepare
        self.assertEqual(os.path.dirname(paths.MANIFEST), paths.PKG)
        with open(paths.MANIFEST) as f:
            m = json.load(f)
        self.assertEqual(m["repo_id"], prepare.REPO_ID)
        self.assertEqual(m["revision"], prepare.REVISION)
        files = m["files"]
        self.assertEqual(len(files), 72)
        new = {step: sum(f["bytes"] for rel, f in files.items() if want(rel)) for step, want in prepare.NEW.items()}
        self.assertEqual(round(new["download"] / 1e9, 1), 35.2)
        self.assertEqual(new["interleave"], 160_003_584 * 80)
        self.assertEqual(new["experts"], 40 * 256 * 1_769_472 + files["qwen4-ext-il-experts/layout.json"]["bytes"])
        self.assertEqual(round(new["mtp"] / 2**20), 487)
        self.assertTrue(all(rel.split("/")[0] in prepare.NAMES.values() for rel in files))


@unittest.skipUnless(sys.platform == "darwin" and shutil.which("clang"), "needs macOS and clang")
class Dependencies(unittest.TestCase):
    def test_pins_match_lock(self):
        """Every == pin in pyproject.toml is requirements-qwen4.txt's version; tiktoken is pinned (the model's
        tokenizer code imports it, and the package installed without it before 0.0.2)."""
        import tomllib
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
            deps = tomllib.load(f)["project"]["dependencies"]
        with open(os.path.join(ROOT, "requirements-qwen4.txt")) as f:
            lock = dict(m.groups() for line in f if (m := re.match(r"\s*([A-Za-z0-9_.\-]+)\s*==\s*(\S+)", line)))
        norm = lambda n: re.sub(r"[-_.]+", "-", n).lower()
        lock = {norm(k): v for k, v in lock.items()}
        pins = {norm(n): v for n, v in (d.split("==") for d in deps if "==" in d)}
        self.assertIn("tiktoken", pins)
        self.assertEqual({n: lock.get(n) for n in pins}, pins)


class Native(Env):
    def test_installed_cache(self):
        """An installed package builds the C helpers into the cache, named by the source's hash, once."""
        os.environ["FASTINK_HOME"] = self.tmp
        with mock.patch.object(paths, "CHECKOUT", False):
            lib = native.library("rowread")
            self.assertEqual(os.path.dirname(lib), os.path.join(self.tmp, "cache", "native"))
            self.assertRegex(os.path.basename(lib), r"^_rowread-[0-9a-f]{16}\.dylib$")
            mtime = os.path.getmtime(lib)
            self.assertEqual(native.library("rowread"), lib)
            self.assertEqual(os.path.getmtime(lib), mtime)
            ctypes.CDLL(lib)
            self.assertEqual([f for f in os.listdir(os.path.dirname(lib)) if not re.match(r"^_rowread-", f)], [])


if __name__ == "__main__":
    unittest.main()
