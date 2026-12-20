"""Camino de lectura.

Local (por defecto): cualquier DB responde desde su estado derivado; consistencia eventual (sin fallos, acotada por
t_sync más la latencia de red; durante una partición, sin cota).

Contra el CA (`consistent=true`): se resuelve en el CA de la vista (una DB que no lo es hace proxy) y este responde
solo tras verificar que su lease sigue vigente, o confirmando con la mayoría de `reachable` que sigue siendo CA.
Un CA aislado que aún no sabe que perdió el lease NO responde como actualizado. No es linealizable globalmente:
otro fragmento puede haber confirmado entradas que esta vista aún no conoce.
"""
from __future__ import annotations


class ReadPath:
    def __init__(self, node):
        raise NotImplementedError   # TODO(DB-9)

    def local(self, fn):
        """Ejecuta una lectura sobre el estado derivado local."""
        raise NotImplementedError   # TODO(DB-9)

    def consistent(self, fn):
        """Lectura contra el CA (con la comprobación de vigencia descrita arriba)."""
        raise NotImplementedError   # TODO(DB-9)
