"""Built-in nuclei, compounds and example phantom designs."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any, Dict, List, Optional

from ..default_phantoms import DEFAULT_COMPOUNDS, default_phantom_design
from ..metabolite_presets import metabolite_presets
from ..units import NUCLEUS_GAMMA_HZ_PER_T, NUCLEUS_SPIN

_EXAMPLES_PACKAGE = "blochsimulator.agent_api"
_EXAMPLES_DIRECTORY = "examples"


def list_nuclei(field_strength_t: Optional[float] = None) -> List[Dict[str, Any]]:
    """Supported nuclei with gyromagnetic ratio and default compound.

    With ``field_strength_t`` each entry also gives the Larmor frequency.
    """
    result = []
    for nucleus, gamma in NUCLEUS_GAMMA_HZ_PER_T.items():
        entry: Dict[str, Any] = {
            "nucleus": nucleus,
            "gamma_hz_per_t": float(gamma),
            "spin": float(NUCLEUS_SPIN[nucleus]),
            "has_compound_presets": bool(metabolite_presets(nucleus)),
        }
        default = DEFAULT_COMPOUNDS.get(nucleus)
        if default is not None:
            entry["default_compound"] = {
                "name": default.name,
                "chemical_shift_ppm": default.chemical_shift_ppm,
                "t1_s": default.t1_s,
                "t2_star_s": default.t2_star_s,
            }
        if field_strength_t is not None:
            entry["larmor_mhz"] = float(gamma) * float(field_strength_t) / 1e6
        result.append(entry)
    return result


def list_compounds(nucleus: Optional[str] = None) -> List[Dict[str, Any]]:
    """Curated compounds with absolute shift, relaxation and literature source.

    These are the presets of the phantom designer.  A peak placed from one has
    ``frequency_ppm = chemical_shift_ppm - spectral_reference_ppm``.
    """
    nuclei = [nucleus] if nucleus is not None else list(NUCLEUS_GAMMA_HZ_PER_T)
    unknown = [item for item in nuclei if item not in NUCLEUS_GAMMA_HZ_PER_T]
    if unknown:
        raise ValueError(
            f"unknown nucleus {unknown[0]!r}; choose one of "
            f"{', '.join(NUCLEUS_GAMMA_HZ_PER_T)}"
        )
    result = []
    for item in nuclei:
        for preset in metabolite_presets(item):
            result.append(
                {
                    "key": preset.key,
                    "nucleus": preset.nucleus,
                    "name": preset.name,
                    "chemical_shift_ppm": float(preset.chemical_shift_ppm),
                    "t1_s": float(preset.t1_s),
                    "t2_star_s": float(preset.t2_star_s),
                    "relaxation_basis": preset.relaxation_basis,
                    "sources": list(preset.source_urls),
                }
            )
    return result


def default_phantom(
    nucleus: str,
    field_strength_t: float,
    spectral_reference_ppm: Optional[float] = None,
) -> Dict[str, Any]:
    """The default sphere the GUI uses for ``nucleus``, as a design dict.

    Without ``spectral_reference_ppm`` the reference sits on the default
    compound, so its peak has ``frequency_ppm = 0``.
    """
    if nucleus not in DEFAULT_COMPOUNDS:
        raise ValueError(
            f"no default phantom for nucleus {nucleus!r}; choose one of "
            f"{', '.join(DEFAULT_COMPOUNDS)}"
        )
    if spectral_reference_ppm is None:
        shift = DEFAULT_COMPOUNDS[nucleus].chemical_shift_ppm
        spectral_reference_ppm = 0.0 if shift is None else float(shift)
    design = default_phantom_design(
        nucleus,
        field_strength_t=float(field_strength_t),
        sequence_reference_ppm=float(spectral_reference_ppm),
    )
    return _json_ready(design.to_dict())


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "item") and callable(value.item):  # numpy scalar
        return value.item()
    return value


def _examples_root():
    return resources.files(_EXAMPLES_PACKAGE).joinpath(_EXAMPLES_DIRECTORY)


def _read_example_file(name: str) -> Dict[str, Any]:
    path = _examples_root().joinpath(f"{name}.json")
    if not path.is_file():
        available = ", ".join(item["name"] for item in list_examples())
        raise ValueError(f"unknown example {name!r}; available: {available}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_examples() -> List[Dict[str, Any]]:
    """Example designs that the test suite loads, validates and simulates."""
    entries = []
    for path in sorted(_examples_root().iterdir(), key=lambda item: item.name):
        if not path.name.endswith(".json"):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        entries.append(
            {
                "name": path.name[: -len(".json")],
                "title": data.get("title", ""),
                "description": data.get("description", ""),
            }
        )
    return entries


def get_example(name: str) -> Dict[str, Any]:
    """One example: ``{name, title, description, design}``."""
    data = _read_example_file(name)
    return {"name": name, **data}
