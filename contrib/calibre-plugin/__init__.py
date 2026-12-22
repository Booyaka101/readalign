"""Calibre InterfaceAction plugin metadata for ReadAlign."""

from __future__ import annotations

from typing import ClassVar

PLUGIN_NAME = "ReadAlign"
PLUGIN_AUTHOR = "Christo Bosch"
PLUGIN_VERSION = (1, 0, 0)
PLUGIN_DESCRIPTION = "Build EPUB 3 Read-Along editions with Media Overlays using readalign."
MINIMUM_CALIBRE_VERSION = (6, 0, 0)

try:
    from calibre.customize import InterfaceActionBase as _InterfaceActionBase
except ImportError:  # pragma: no cover - exercised when Calibre is not installed
    class _InterfaceActionBase:
        """Minimal stub so plugin metadata remains importable outside Calibre."""

        name = ""
        description = ""
        supported_platforms: ClassVar[list[str]] = []
        author = ""
        version = (0, 0, 0)
        minimum_calibre_version = (0, 0, 0)
        actual_plugin = ""


class ReadAlignPlugin(_InterfaceActionBase):
    """Entry point registered by Calibre to load :class:`ReadAlignAction`."""

    name = PLUGIN_NAME
    description = PLUGIN_DESCRIPTION
    supported_platforms: ClassVar[list[str]] = ["windows", "osx", "linux"]
    author = PLUGIN_AUTHOR
    version = PLUGIN_VERSION
    minimum_calibre_version = MINIMUM_CALIBRE_VERSION
    actual_plugin = "calibre_plugins.readalign_plugin.action:ReadAlignAction"

    def is_customizable(self) -> bool:
        return False
