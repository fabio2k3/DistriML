"""Reglas de modularidad: cada tipo de nodo se empaqueta en su propia imagen, así que sus módulos no pueden
depender de los de otro tipo ni arrastrar librerías que su imagen no instala.

Se comprueba de forma estática (analizando los `import`), sin ejecutar nada.
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "distriml"
STD = set(sys.stdlib_module_names)

# Qué paquetes de `distriml` puede importar cada uno (además de sí mismo).
ALLOWED = {
    "common": set(),
    "discovery": {"common"},
    "storage": {"common"},
    "worker": {"common", "discovery"},
    "client": {"common"},
    "api": {"common"},
    "db": {"common", "discovery", "storage", "api"},
}

# Librerías externas que instala cada imagen (ver requirements/*.txt).
THIRD_PARTY = {
    "client": {"httpx"},
    "worker": {"numpy", "sklearn", "httpx", "fastapi", "uvicorn", "pydantic", "starlette"},
    "db": {"numpy", "sklearn", "httpx", "fastapi", "uvicorn", "pydantic", "starlette"},
}


def _modules() -> dict[str, set[str]]:
    mods = {}
    for p in PKG.rglob("*.py"):
        name = ".".join(p.relative_to(ROOT).with_suffix("").parts)
        if name.endswith(".__init__"):
            name = name[: -len(".__init__")]
        imps = set()
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Import):
                imps |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                imps.add(n.module)
                imps |= {f"{n.module}.{a.name}" for a in n.names}
        mods[name] = imps
    return mods


MODS = _modules()


def _closure(entry: str) -> tuple[set[str], set[str]]:
    """Módulos de distriml y librerías externas que arrastra un módulo, de forma transitiva."""
    seen, stack, ext = set(), [entry], set()
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        for i in MODS.get(m, ()):
            if i.startswith("distriml"):
                j = i
                while j and j not in MODS:
                    j = j.rpartition(".")[0]
                if j:
                    stack.append(j)
            elif i.split(".")[0] not in STD:
                ext.add(i.split(".")[0])
    return seen, ext


def test_packages_only_import_what_they_may():
    for name, imps in MODS.items():
        parts = name.split(".")
        if len(parts) < 2:
            continue
        pkg = parts[1]
        for i in imps:
            if i.startswith("distriml."):
                target = i.split(".")[1]
                assert target == pkg or target in ALLOWED.get(pkg, set()), \
                    f"{name} importa {i}: el paquete '{pkg}' no puede depender de '{target}'"


def test_images_do_not_need_foreign_libraries():
    entries = {
        "client": [m for m in MODS if m.startswith("distriml.client")],
        "worker": [m for m in MODS if m.startswith("distriml.worker") or m.startswith("distriml.discovery")
                   or m.startswith("distriml.storage")],
        "db": [m for m in MODS if m.startswith("distriml.db")],
    }
    for role, entry_modules in entries.items():
        for m in entry_modules:
            _, ext = _closure(m)
            extra = ext - THIRD_PARTY[role]
            assert not extra, f"{m} arrastra {sorted(extra)}, que la imagen '{role}' no instala"


def test_requirements_cover_each_image():
    def pins(role):
        names = set()
        for line in (ROOT / "requirements" / f"{role}.txt").read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                names.add(line.split("==")[0].split("[")[0].replace("-", "_").lower())
        return names

    aliases = {"scikit_learn": "sklearn"}
    for role in ("client", "worker", "db"):
        installed = {aliases.get(n, n) for n in pins(role)}
        assert THIRD_PARTY[role] <= installed | {"starlette"}, \
            f"requirements/{role}.txt no cubre {sorted(THIRD_PARTY[role] - installed)}"
