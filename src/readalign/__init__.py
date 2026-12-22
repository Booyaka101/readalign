"""readalign: build an EPUB 3 with Media Overlays from an audiobook and the matching ebook."""

__version__ = "1.6.0"

from .api import BuildOptions, BuildResult, build_book, check_book

__all__ = [
    "BuildOptions",
    "BuildResult",
    "__version__",
    "build_book",
    "check_book",
]
