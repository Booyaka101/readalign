"""readalign: build an EPUB 3 with Media Overlays from an audiobook and the matching ebook."""

__version__ = "1.7.0"

from .api import (
    BuildOptions,
    BuildResult,
    PatchOptions,
    ProofOptions,
    batch_build,
    build_book,
    check_book,
    diagnose_environment,
    format_doctor_report,
    patch_book,
    proof_book,
)

__all__ = [
    "BuildOptions",
    "BuildResult",
    "PatchOptions",
    "ProofOptions",
    "__version__",
    "batch_build",
    "build_book",
    "check_book",
    "diagnose_environment",
    "format_doctor_report",
    "patch_book",
    "proof_book",
]
