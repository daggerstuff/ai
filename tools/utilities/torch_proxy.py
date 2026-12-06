"""
Lazy loading proxy for optional or environment-sensitive torch imports.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any, ClassVar


class _TorchLoader:
    """Caches the torch module (or its import error) after first access."""

    module: ClassVar[ModuleType | None] = None
    import_error: ClassVar[Exception | None] = None


def _load_torch() -> ModuleType:
    if _TorchLoader.module is not None:
        return _TorchLoader.module

    if _TorchLoader.import_error is not None:
        raise _TorchLoader.import_error

    try:
        _TorchLoader.module = import_module("torch")
        return _TorchLoader.module
    except Exception as exc:
        _TorchLoader.import_error = RuntimeError(
            "torch is unavailable in this environment; loading is intentionally deferred."
        )
        _TorchLoader.import_error.__cause__ = exc
        raise _TorchLoader.import_error from exc


class _TorchModuleProxy:
    """Proxy object for :mod:`torch` that defers import until first attribute access."""

    def __getattr__(self, name: str) -> Any:
        return getattr(_load_torch(), name)

    def __dir__(self) -> list[str]:
        try:
            return dir(_load_torch())
        except Exception:
            return []


class _TorchAttrProxy:
    """Proxy for an attribute on the lazily imported torch module."""

    def __init__(self, attribute: str) -> None:
        self._attribute = attribute

    def __getattr__(self, name: str) -> Any:
        return getattr(getattr(_load_torch(), self._attribute), name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._getattr_callable()(*args, **kwargs)

    def _getattr_callable(self) -> Any:
        return getattr(_load_torch(), self._attribute)


nn = _TorchAttrProxy("nn")
torch = _TorchModuleProxy()
