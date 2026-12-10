"""Sphinx configuration for the iontenp documentation."""

from importlib import metadata

project = "iontenp"
author = "Yuken Ohshiro"
try:
    release = metadata.version("iontenp")
except metadata.PackageNotFoundError:  # building from a checkout without installing
    release = "unknown"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinxcontrib.mermaid",
]

source_suffix = {".md": "markdown"}
exclude_patterns = [
    "_build",
    # Withheld from the v1.0.0 public release.
    "user-guide/plane-parallel-shock.md",
    "physics-numerics/prescribed-flow.md",
    "api/plane_parallel_shock.md",
]

myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3
myst_fence_as_directive = ["mermaid"]

# The API pages import the package. PyAtomDB asks for interactive setup when it
# is imported without configured AtomDB files, so it is replaced by a mock.
autodoc_mock_imports = ["pyatomdb"]
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
napoleon_google_docstring = False
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "astropy": ("https://docs.astropy.org/en/stable/", None),
}

html_theme = "sphinx_book_theme"
html_title = "iontenp"
html_theme_options = {
    "repository_url": "https://github.com/Yuken625/iontenp",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "show_toc_level": 2,
}
