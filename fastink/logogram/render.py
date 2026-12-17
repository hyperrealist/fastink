"""fingerprint document -> SVG text. No model, GPU or engine; standard library only."""
from . import fingerprint, mapping, svg


def render(doc, token_index=0, theme="light", size=1024, bare=False, filters=True, backdrop=True, check=True):
    if check:
        fingerprint.validate(doc, deep=False)
    g = fingerprint.glyph_input(doc, token_index)
    return svg.to_svg(mapping.build(g), theme=theme, size=size, bare=bare, filters=filters, backdrop=backdrop)
