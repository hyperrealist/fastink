"""fastink: a research inference engine for Apple Silicon (MLX and Metal). See README.md.

The package imports nothing heavy: mlx and the model load only when a command or module asks for them.
"""
try:
    from ._version import __version__      # written by setuptools-scm when the package is built or installed
except ImportError:                         # a checkout that was never built
    __version__ = "0+unknown"
