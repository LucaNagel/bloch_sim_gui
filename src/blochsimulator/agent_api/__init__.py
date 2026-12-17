"""Machine-readable reference for building phantoms with AI assistants.

The functions here need no extra dependency: they describe the saved
phantom-design format as JSON Schema, list the built-in compounds and examples,
and check a design while collecting every problem with the field it concerns.
:mod:`blochsimulator.agent_api.server` exposes them as an MCP server
(``pip install "blochsimulator[mcp]"``, command ``blochsim-mcp``).
"""

from .catalog import (
    get_example,
    list_compounds,
    list_examples,
    list_nuclei,
)
from .schema import SCHEMA_VERSION, phantom_design_schema
from .validation import validate_phantom_design

__all__ = [
    "SCHEMA_VERSION",
    "get_example",
    "list_compounds",
    "list_examples",
    "list_nuclei",
    "phantom_design_schema",
    "validate_phantom_design",
]
