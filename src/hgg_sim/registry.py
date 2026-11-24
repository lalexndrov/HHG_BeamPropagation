"""Name -> class registries used to build simulations from configuration files.

New geometries, pulses and medium models become available in config files by
decorating the class, e.g.::

    from hgg_sim.registry import MEDIA

    @MEDIA.register("my_surrogate")
    class MySurrogate(Medium):
        ...
"""
from __future__ import annotations

from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def deco(cls: type[T]) -> type[T]:
            if name in self._items and self._items[name] is not cls:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self._items[name] = cls
            cls.registry_name = name
            return cls
        return deco

    def get(self, name: str) -> type[T]:
        try:
            return self._items[name]
        except KeyError:
            known = ", ".join(sorted(self._items))
            raise KeyError(f"unknown {self.kind} '{name}'; known: {known}") from None

    def names(self) -> list[str]:
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        return name in self._items


GEOMETRIES: Registry = Registry("geometry")
PULSES: Registry = Registry("pulse")
MEDIA: Registry = Registry("medium")
