"""Logogram tests: determinism and data integrity. No model or GPU.

    python3 -m unittest discover -s tests -v          (from the repository root, Python 3.9+)

The smoke (SVG) tests need only the standard library; the glass (PNG) tests need numpy, scipy and Pillow and are
skipped without them. FASTINK_ALT_PYTHON=/path/to/another/python also renders the example SVG under that interpreter
and compares bytes.
"""
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from fastink.logogram import SMOKE_VERSION, fingerprint as F, render as R  # noqa: E402

EXAMPLE = os.path.join(ROOT, "docs", "logogram", "example-fingerprint.json")
EXAMPLE_PNG = {t: os.path.join(ROOT, "docs", "logogram", f"example-{t}.png") for t in ("light", "dark")}
HAVE_GLASS = all(importlib.util.find_spec(m) is not None for m in ("numpy", "scipy", "PIL"))
# sha256 of the smoke SVG render(example, token 0, light) per SMOKE_VERSION. A change here is a change of the artwork:
# bump SMOKE_VERSION and add the value (and update the example SVGs in docs/logogram/).
GOLDEN = {("0.1.0", 0, "light"): "b95c51f9584d5b553e8d749ed312d03aa8071dedb781c55c4b817a8ff76b4ed6",
          ("0.2.0", 0, "light"): "ec6e79f86be874aa7c334196d6b5727521a9dfe042755f94b7f39cc4975c79c0"}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def bf16_round(x):
    """float -> nearest bfloat16 (round half to even), as float."""
    u = struct.unpack(">I", struct.pack(">f", x))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", u))[0], u >> 16


def synthetic(num_layers=24, num_experts=64, top_k=4, tokens=3, seed=7, logits=True):
    """A small fingerprint for another model shape: bf16 logits, softmax, top-k, renormalised, bf16 weights."""
    rnd = random.Random(seed)
    toks = []
    for i in range(tokens):
        layers = []
        for layer in range(num_layers):
            lg = [bf16_round(rnd.random() * 8.0 - 4.0)[0] for _ in range(num_experts)]
            m = max(lg)
            e = [math.exp(x - m) for x in lg]
            s = sum(e)
            p = [x / s for x in e]
            top = sorted(range(num_experts), key=lambda j: (-p[j], -lg[j], j))[:top_k]
            st = sum(p[j] for j in top)
            ws = [bf16_round(p[j] / st) for j in top]
            order = sorted(range(top_k), key=lambda j: (-ws[j][0], -lg[top[j]], top[j]))
            L = {"layer": layer, "experts": [top[j] for j in order], "weights": [ws[j][0] for j in order],
                 "weights_bf16_bits": [ws[j][1] for j in order],
                 "moe_out_l2": 1.0 + rnd.random() * 20.0}
            if logits:
                L["router_logits"] = lg
            layers.append(L)
        toks.append({"index": i, "token_id": 1000 + i, "text": f"tok{i}", "layers": layers})
    doc = {"format": F.FORMAT, "format_version": F.FORMAT_VERSION,
           "model": {"num_layers": num_layers, "num_experts": num_experts, "top_k": top_k},
           "request": {"messages": [{"role": "user", "content": "SECRET-PROMPT"}]},
           "generated": {"text": "SECRET-OUTPUT"}, "tokens": toks}
    return F.seal(doc)


def example():
    if not os.path.exists(EXAMPLE):
        raise unittest.SkipTest("docs/logogram/example-fingerprint.json not present")
    return F.load(EXAMPLE)


class Determinism(unittest.TestCase):
    def test_repeat_renders_identical(self):
        d = synthetic()
        self.assertEqual(R.render(d), R.render(copy.deepcopy(d)))

    def test_independent_of_hash_seed_and_process(self):
        d = synthetic()
        here = sha(R.render(d))
        code = ("import sys, json, hashlib; sys.path.insert(0, sys.argv[1]); "
                "from fastink.logogram import render; d = json.load(open(sys.argv[2])); "
                "print(hashlib.sha256(render.render(d).encode()).hexdigest())")
        tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"logogram-test-{os.getpid()}.json")
        with open(tmp, "w") as f:
            json.dump(d, f)
        try:
            for seed in ("0", "1", "12345"):
                env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
                out = subprocess.run([sys.executable, "-c", code, ROOT, tmp], env=env, capture_output=True,
                                     text=True, check=True).stdout.strip()
                self.assertEqual(out, here, f"PYTHONHASHSEED={seed}")
        finally:
            os.remove(tmp)

    def test_key_order_does_not_matter(self):
        d = synthetic()
        shuffled = json.loads(json.dumps(d, sort_keys=True))
        self.assertEqual(R.render(d), R.render(shuffled))

    def test_golden_example(self):
        d = example()
        key = (SMOKE_VERSION, 0, "light")
        if key not in GOLDEN:
            self.skipTest(f"no golden hash for renderer {SMOKE_VERSION}")
        self.assertEqual(sha(R.render(d, 0, "light")), GOLDEN[key],
                         "the artwork changed: bump SMOKE_VERSION and update GOLDEN and docs/logogram/")

    def test_alt_python(self):
        alt = os.environ.get("FASTINK_ALT_PYTHON")
        if not alt:
            self.skipTest("set FASTINK_ALT_PYTHON to compare against another interpreter")
        d = example()
        code = ("import sys, json, hashlib; sys.path.insert(0, sys.argv[1]); "
                "from fastink.logogram import render; d = json.load(open(sys.argv[2])); "
                "print(hashlib.sha256(render.render(d).encode()).hexdigest())")
        out = subprocess.run([alt, "-c", code, ROOT, EXAMPLE], capture_output=True, text=True, check=True,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1")).stdout.strip()
        self.assertEqual(out, sha(R.render(d)))

    def test_light_and_dark_same_geometry(self):
        d = synthetic()
        light, dark = R.render(d, theme="light"), R.render(d, theme="dark")
        self.assertNotEqual(light, dark)
        strip = lambda s: [ln for ln in s.split('"') if not ln.startswith("#")]  # noqa: E731
        self.assertEqual(strip(light), strip(dark))

    def test_backdrop_and_filters_options(self):
        d = synthetic()
        self.assertIn("<rect", R.render(d))
        self.assertNotIn("<rect", R.render(d, backdrop=False))
        self.assertIn("<filter", R.render(d))
        self.assertNotIn("<filter", R.render(d, filters=False))

    def test_tokens_differ(self):
        d = synthetic()
        self.assertNotEqual(R.render(d, 0), R.render(d, 1))

    def test_routing_change_changes_glyph(self):
        d = synthetic()
        e = copy.deepcopy(d)
        L = e["tokens"][0]["layers"][3]
        L["experts"][0] = next(x for x in range(64) if x not in L["experts"])
        e.pop("integrity")
        self.assertNotEqual(R.render(d), R.render(e))

    def test_last_bit_of_derived_floats_does_not_change_glyph(self):
        """Two captures of one computation can differ in the last bit of an entropy (Python 3.12 changed how sum()
        adds floats) or a norm; the random choices are keyed by the routing alone, so the drawing stays the same."""
        docs = [synthetic()] + ([example()] if os.path.exists(EXAMPLE) else [])
        for d in docs:
            e = copy.deepcopy(d)
            e.pop("integrity", None)
            n = 0
            for t in e["tokens"]:
                for L in t["layers"]:
                    for k in ("router_entropy_nats", "topk_entropy_nats", "moe_in_l2", "moe_out_l2"):
                        if L.get(k) is not None:
                            L[k] = math.nextafter(L[k], math.inf)
                            n += 1
            self.assertGreater(n, 0)
            for tok in (0, 1):
                self.assertEqual(R.render(d, tok), R.render(e, tok))


class Integrity(unittest.TestCase):
    def test_synthetic_validates(self):
        F.validate(synthetic(), deep=True)

    def test_example_validates(self):
        ran = F.validate(example(), deep=True)
        self.assertIn("integrity", ran)

    def test_example_is_qwen4(self):
        d = example()
        m = d["model"]
        self.assertEqual((m["num_layers"], m["num_experts"], m["top_k"]), (40, 256, 8))
        t0 = d["tokens"][0]
        self.assertEqual(len(t0["layers"]), 40)
        self.assertIn("router_logits", t0["layers"][0])
        self.assertFalse(d["verification"]["instrumentation_changed_output"])
        p = d["forward_passes"][t0["produced_by_pass"]]
        self.assertEqual(p["positions"], [t0["input_position"], t0["input_position"]])

    def test_bf16_bits_match(self):
        for t in example()["tokens"]:
            for L in t["layers"]:
                self.assertEqual([F._bf16_to_float(b) for b in L["weights_bf16_bits"]], L["weights"])

    def tamper(self, doc, fn, deep=True):
        d = copy.deepcopy(doc)
        fn(d)
        with self.assertRaises(F.FingerprintError):
            F.validate(d, deep=deep)

    def test_tamper_detected(self):
        d = synthetic()

        def swap_weight(x):
            w = x["tokens"][1]["layers"][2]["weights"]
            w[0], w[1] = w[1], w[0]

        def change_expert(x):
            L = x["tokens"][0]["layers"][0]
            L["experts"][1] = next(e for e in range(64) if e not in L["experts"])

        def change_weight_resealed(x):
            x["tokens"][0]["layers"][0]["weights"][0] += 2 ** -8
            x.update(F.seal(x))

        self.tamper(d, swap_weight, deep=False)
        self.tamper(d, change_expert, deep=False)          # integrity digest
        self.tamper(d, lambda x: x["integrity"].update(routing_sha256="0" * 64), deep=False)
        self.tamper(d, lambda x: x["generated"].update(text="other"), deep=False)   # document digest
        self.tamper(d, change_weight_resealed)             # resealed, but bits and logits disagree
        self.tamper(d, lambda x: x["model"].update(top_k=5), deep=False)
        self.tamper(d, lambda x: x["tokens"][0]["layers"].pop(), deep=False)

    def test_not_top_k_detected(self):
        d = synthetic()
        L = d["tokens"][0]["layers"][0]
        lg = L["router_logits"]
        worst = min(range(64), key=lambda j: lg[j])
        L["experts"][-1] = worst
        d = F.seal(d)
        with self.assertRaises(F.FingerprintError):
            F.validate(d, deep=True)

    def test_missing_optional_fields_render(self):
        d = synthetic(logits=False)
        for t in d["tokens"]:
            for L in t["layers"]:
                L.pop("moe_out_l2")
                L.pop("weights_bf16_bits")
        d = F.seal(d)
        F.validate(d, deep=True)
        self.assertTrue(R.render(d).startswith("<svg"))
        minimal = {"format": F.FORMAT, "format_version": 1, "model": d["model"],
                   "tokens": [{"index": 0, "layers": [{"layer": L["layer"], "experts": L["experts"],
                                                        "weights": L["weights"]} for L in d["tokens"][0]["layers"]]}]}
        self.assertTrue(R.render(minimal).startswith("<svg"))

    def test_other_model_shapes(self):
        for shape in ((24, 64, 4), (2, 8, 2), (61, 384, 8)):
            d = synthetic(*shape, tokens=1)
            F.validate(d, deep=True)
            self.assertTrue(R.render(d).startswith("<svg"), shape)

    def test_unknown_version_refused(self):
        d = synthetic()
        d["format_version"] = 2
        with self.assertRaises(F.FingerprintError):
            R.render(d)


class Privacy(unittest.TestCase):
    def test_svg_has_no_text(self):
        d = synthetic()
        for bare in (False, True):
            s = R.render(d, bare=bare)
            for needle in ("SECRET", "tok0", "1000", "<text"):
                self.assertNotIn(needle, s)

    def test_example_svg_has_no_prompt(self):
        d = example()
        s = R.render(d)
        for needle in ("intelligence", "What", d["generated"]["text"][:12]):
            self.assertNotIn(needle, s)

    def test_redacted_renders_the_same(self):
        d = synthetic()
        r = F.redact(d)
        for k in ("request", "generated"):
            self.assertNotIn(k, r)
        self.assertNotIn("SECRET", json.dumps(r))
        self.assertNotIn("token_id", json.dumps(r["tokens"]))
        self.assertEqual(r["integrity"]["routing_sha256"], d["integrity"]["routing_sha256"])
        F.validate(r, deep=True)
        self.assertEqual(R.render(r), R.render(d))

    def test_redacted_example(self):
        d = example()
        r = F.redact(d)
        txt = json.dumps(r)
        self.assertNotIn("intelligence", txt)
        self.assertNotIn(d["generated"]["text"][:12], txt)
        self.assertEqual(R.render(r), R.render(d))
        self.assertEqual(r["integrity"]["routing_sha256"], d["integrity"]["routing_sha256"])

    def test_example_has_no_local_paths(self):
        if not os.path.exists(EXAMPLE):
            self.skipTest("no example")
        with open(EXAMPLE, encoding="utf-8") as f:
            txt = f.read()
        for needle in ("/Users/", "/home/", "/private/", os.path.expanduser("~")):
            self.assertNotIn(needle, txt)


class Isolation(unittest.TestCase):
    def test_renderer_imports_nothing_heavy(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); "
                "from fastink.logogram import render, cli, fingerprint, glass; "
                "bad = [m for m in ('mlx', 'numpy', 'fastq4', 'mlx_vlm', 'transformers') if m in sys.modules]; "
                "print(','.join(bad))")
        out = subprocess.run([sys.executable, "-c", code, ROOT], capture_output=True, text=True, check=True,
                             env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1")).stdout.strip()
        self.assertEqual(out, "")

    def test_render_path_uses_no_libm(self):
        """The render path must not call math.* transcendental functions (platform libm results can differ)."""
        import ast
        for name in ("mapping.py", "ink.py", "svg.py", "render.py", "rng.py"):
            with open(os.path.join(ROOT, "fastink", "logogram", name), encoding="utf-8") as f:
                src = f.read()
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
                    self.fail(f"{name} uses math.{node.attr}")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sum":
                    self.fail(f"{name} uses sum() (its float rounding changed in Python 3.12)")


def png_chunks(data):
    """[(type, payload)] of a PNG file."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    out, i = [], 8
    while i < len(data):
        n = struct.unpack(">I", data[i:i + 4])[0]
        out.append((data[i + 4:i + 8].decode("ascii"), data[i + 8:i + 8 + n]))
        i += 12 + n
    return out


@unittest.skipUnless(HAVE_GLASS, "the glass look needs numpy, scipy and Pillow")
class Glass(unittest.TestCase):
    """The default look. Each drawing is made at 960 px or more (about 1-2 s), so the tests draw few."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        from PIL import Image
        from fastink.logogram import glass as G
        cls.np, cls.Image, cls.G = np, Image, G

    def decode(self, png):
        return self.np.asarray(self.Image.open(io.BytesIO(png)))

    def test_example_matches_reference(self):
        """Token 0 at 1200 px against docs/logogram/example-light.png. With the same numpy and scipy the pixels are
        identical; other versions moved at most 1 level on 0.001 % of the pixels (numpy 2.3.5 and scipy 1.17.0 vs
        2.5.5 and 1.18.1, measured at 2400 px), so this allows 2 levels on 0.1 %."""
        if not os.path.exists(EXAMPLE_PNG["light"]):
            self.skipTest("no example PNG")
        got = self.decode(self.G.render(example(), 0, "light", 1200)).astype(int)
        ref = self.np.asarray(self.Image.open(EXAMPLE_PNG["light"])).astype(int)
        self.assertEqual(got.shape, ref.shape)
        diff = abs(got - ref)
        self.assertLessEqual(int(diff.max()), 2, "the artwork changed: bump GLASS_VERSION and the example PNGs")
        self.assertLessEqual(float((diff > 0).mean()), 0.001)

    def test_dark_example_is_the_light_one_inverted(self):
        if not all(os.path.exists(p) for p in EXAMPLE_PNG.values()):
            self.skipTest("no example PNGs")
        light, dark = (self.np.asarray(self.Image.open(EXAMPLE_PNG[t])).astype(int) for t in ("light", "dark"))
        self.assertTrue((dark == 255 - light).all())

    def test_themes(self):
        np, G = self.np, self.G
        a = np.arange(256, dtype=np.uint8).reshape(16, 16)
        self.assertTrue((np.asarray(G.image(a, "light")) == 255 - a).all())
        self.assertTrue((np.asarray(G.image(a, "dark")) == a).all())
        for theme, ink in (("light", 0), ("dark", 255)):
            la = np.asarray(G.image(a, theme, transparent=True))
            self.assertTrue((la[:, :, 0] == ink).all() and (la[:, :, 1] == a).all(), theme)
        with self.assertRaises(ValueError):
            G.image(a, "sepia")

    def test_repeat_identical_routing_and_variant_change_it(self):
        G = self.G
        data, ne = G.layers(synthetic(40, 256, 8, tokens=1))
        a = G.alpha(data, size=96, num_experts=ne)
        self.assertTrue((G.alpha(data, size=96, num_experts=ne) == a).all())
        changed = [list(layer) for layer in data]
        used = {e for e, _ in changed[5]}
        e, w = changed[5][-1]
        changed[5][-1] = (next(x for x in range(ne) if x not in used), w)
        self.assertFalse((G.alpha(changed, size=96, num_experts=ne) == a).all())
        self.assertFalse((G.alpha(data, size=96, variant=1, num_experts=ne) == a).all())

    def test_other_model_shapes(self):
        for shape in ((24, 64, 4), (2, 8, 2)):
            png = self.G.render(synthetic(*shape, tokens=1), size=96)
            self.assertEqual(self.decode(png).shape, (96, 96), shape)

    def test_png_holds_no_text_but_the_comment(self):
        G, d = self.G, synthetic()
        png = G.render(d, size=96)
        for needle in (b"SECRET", b"tok0", b"1000"):
            self.assertNotIn(needle, png)
        chunks = png_chunks(png)
        text = [(t, p) for t, p in chunks if t in ("tEXt", "iTXt", "zTXt", "eXIf", "tIME")]
        self.assertEqual(text, [("tEXt", b"Comment\x00" + G.comment(d).encode())])
        self.assertIn(F.glyph_input(d)["seed"], G.comment(d))
        bare = G.png(G.image(self.decode(png) * 0), None)
        self.assertEqual([t for t, _ in png_chunks(bare) if t in ("tEXt", "iTXt", "zTXt", "eXIf", "tIME")], [])

    def test_redacted_draws_the_same(self):
        d = synthetic()
        self.assertEqual(self.G.layers(F.redact(d)), self.G.layers(d))

    def test_size_range(self):
        data, ne = self.G.layers(synthetic(tokens=1))
        for size in (63, 4097):
            with self.assertRaises(self.G.GlassError):
                self.G.alpha(data, size=size, num_experts=ne)

    def test_cli(self):
        if not os.path.exists(EXAMPLE):
            self.skipTest("no example")
        from fastink.logogram import cli
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "x.png")
            self.assertEqual(cli.main(["--from", EXAMPLE, "-o", out, "--size", "96", "--theme", "both"]), 0)
            light, dark = (self.np.asarray(self.Image.open(os.path.join(tmp, f"x-{t}.png"))).astype(int)
                           for t in ("light", "dark"))
            self.assertTrue((dark == 255 - light).all())
            svg = os.path.join(tmp, "y.svg")
            self.assertEqual(cli.main(["--from", EXAMPLE, "-o", svg, "--style", "smoke"]), 0)
            with open(svg, encoding="utf-8") as f:
                self.assertTrue(f.read().startswith("<svg"))
            for bad in (["-o", svg], ["-o", out, "--png"], ["-o", svg, "--style", "smoke", "--variant", "1"]):
                with self.assertRaises(SystemExit):
                    cli.main(["--from", EXAMPLE] + bad)


if __name__ == "__main__":
    unittest.main()
