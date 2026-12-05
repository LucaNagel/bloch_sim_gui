"""Sphinx configuration of the Bloch Simulator documentation.

Build locally with ``pip install -e ".[docs]"`` and ``make -C docs html``;
Read the Docs uses ``.readthedocs.yaml`` in the repository root.
"""

import os
import re
import shutil
import sys

DOCS_DIR = os.path.abspath(os.path.dirname(__file__))
REPOSITORY = os.path.dirname(DOCS_DIR)

# The installed package is preferred; the source tree is the fallback for a
# checkout whose kernels were built in place.
sys.path.append(os.path.join(REPOSITORY, "src"))

# Matplotlib writes its cache into the build folder, not the home directory.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(DOCS_DIR, "_build", "mplconfig"))
try:  # Build the font cache now, so no notebook prints "building the font cache".
    import matplotlib.font_manager  # noqa: F401
except ImportError:
    pass
# Qt widgets are imported by some modules; no display is needed to document them.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


# -- Project information -----------------------------------------------------

project = "Bloch Simulator"
copyright = "2025-2026, Luca Nagel"
author = "Luca Nagel"

# Kept as a literal: bump_version.py rewrites this line.
release = "2.9.8"
version = release


# -- Tutorial notebooks ------------------------------------------------------

# The notebooks live in examples/ and tutorials/ so that users find them in
# the repository. Sphinx only reads files below docs/, so they are copied into
# docs/tutorials/notebooks/ (ignored by git) on every build.
NOTEBOOK_SOURCES = {
    "run_bloch_sim.ipynb": "examples/run_bloch_sim.ipynb",
    "spin_echo_reproduction.ipynb": "examples/spin_echo_reproduction.ipynb",
    "spin_echo_analysis.ipynb": "examples/spin_echo_analysis.ipynb",
    "spin_echo_analysis_data.h5": "examples/spin_echo_analysis_data.h5",
    "load_bloch_project.ipynb": "examples/load_bloch_project.ipynb",
    "load_exported_results.ipynb": "examples/load_exported_results.ipynb",
    "ss_bssfp_spoiling_validation.ipynb": "tutorials/ss_bssfp_spoiling_validation.ipynb",
}
NOTEBOOK_DIR = os.path.join(DOCS_DIR, "tutorials", "notebooks")


def _copy_notebooks() -> None:
    os.makedirs(NOTEBOOK_DIR, exist_ok=True)
    for name, source in NOTEBOOK_SOURCES.items():
        source_path = os.path.join(REPOSITORY, source)
        target_path = os.path.join(NOTEBOOK_DIR, name)
        if not os.path.exists(source_path):
            continue
        if os.path.exists(target_path) and os.path.getmtime(
            target_path
        ) >= os.path.getmtime(source_path):
            continue
        shutil.copy2(source_path, target_path)


_copy_notebooks()


# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_autodoc_typehints",
    "myst_nb",
    "sphinx_copybutton",
    "sphinx_design",
]

templates_path = ["_templates"]

# Only the pages listed in a toctree belong to the site. Planning notes,
# benchmark logs and agent prompts stay in the repository but are not built.
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "icon",
    "*.json",
    "dynamic_metal_feasibility.md",
    "dynamic_simulation_performance.md",
    "free_mode_ahp_performance.md",
    "native_kernel_validation.md",
    "sequence_simulation_plan.md",
    "sequence_simulation_roadmap.md",
    "simulation_acceleration_*.md",
    "ui_module_split_plan.md",
    "TUTORIAL_MODE.md",
    "tutorials/notebooks/*.h5",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
}

# -- MyST / notebooks --------------------------------------------------------

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "dollarmath",
    "substitution",
]
myst_heading_anchors = 4
myst_substitutions = {"release": release}

# "cache" runs a notebook only when its code changed. Set
# BLOCHSIM_DOCS_EXECUTE=off for a quick build without running anything.
nb_execution_mode = os.environ.get("BLOCHSIM_DOCS_EXECUTE", "cache")
nb_execution_timeout = int(os.environ.get("BLOCHSIM_DOCS_TIMEOUT", "600"))
nb_execution_raise_on_error = True
nb_execution_show_tb = True
nb_merge_streams = True
# These notebooks read a project or exported result of the user; they are
# shown as recipes without output.
nb_execution_excludepatterns = [
    "tutorials/notebooks/load_bloch_project.ipynb",
    "tutorials/notebooks/load_exported_results.ipynb",
    # Stored outputs are shown; the full validation takes several minutes.
    "tutorials/notebooks/ss_bssfp_spoiling_validation.ipynb",
]

# -- API reference -----------------------------------------------------------

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = True
typehints_document_rtype = True
always_document_param_types = False

# Existing docstrings use mixed styles; their formatting warnings should not
# hide real problems such as broken cross references between pages.
suppress_warnings = [
    "myst.header",
    "autodoc",
    "autosummary",
    "docutils",
    "ref.python",
]

# -- HTML output -------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_title = f"Bloch Simulator {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_logo = None
html_theme_options = {
    "github_url": "https://github.com/LucaNagel/bloch_sim_gui",
    "icon_links": [
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/blochsimulator/",
            "icon": "fa-brands fa-python",
        },
    ],
    "header_links_before_dropdown": 6,
    "navbar_align": "left",
    "show_toc_level": 2,
    "secondary_sidebar_items": ["page-toc", "edit-this-page"],
    "use_edit_page_button": True,
}
html_context = {
    "github_user": "LucaNagel",
    "github_repo": "bloch_sim_gui",
    "github_version": "main",
    "doc_path": "docs",
    "default_mode": "auto",
}


# -- GitHub alerts -----------------------------------------------------------

# The Markdown guides are also read on GitHub and use its alert syntax
# ("> [!NOTE]"). MyST has no such syntax, so it becomes an admonition here.
_ALERT = re.compile(
    r"^> \[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\][ \t]*\n((?:>.*(?:\n|$))*)",
    re.MULTILINE,
)
_ALERT_DIRECTIVE = {
    "NOTE": "note",
    "TIP": "tip",
    "IMPORTANT": "important",
    "WARNING": "warning",
    "CAUTION": "caution",
}


def _replace_alert(match: re.Match) -> str:
    body = re.sub(r"^> ?", "", match.group(2), flags=re.MULTILINE).rstrip("\n")
    return f":::{{{_ALERT_DIRECTIVE[match.group(1)]}}}\n{body}\n:::\n"


def _convert_github_alerts(app, docname, source) -> None:
    if app.env.doc2path(docname).suffix == ".md":
        source[0] = _ALERT.sub(_replace_alert, source[0])


def setup(app):
    app.connect("source-read", _convert_github_alerts)
