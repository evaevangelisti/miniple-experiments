"""
Configure Sphinx, Markdown sources and the Google-style API reference.
"""

from importlib import metadata

# Project information.
project = "MiniPLE experiments"
"""Project name displayed in the documentation."""

author = "Eva Evangelisti"
"""Author of the experiment manager."""

project_copyright = "2026, Eva Evangelisti"
"""Copyright notice for the documentation."""

release = metadata.version("miniple-experiments")
"""Installed distribution version shown in the reference."""

# Documentation sources and extensions.
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
"""Extensions for Markdown, API documentation and source links."""

# Docstring rendering.
napoleon_google_docstring = True
"""Read Google-style docstrings."""

napoleon_numpy_docstring = False
"""Use Google sections throughout the reference."""

napoleon_use_ivar = True
"""Render documented attributes as instance variables."""

autodoc_member_order = "bysource"
"""List documented members in source order."""

autodoc_typehints = "description"
"""Place type annotations in parameter and return descriptions."""

# HTML presentation.
html_theme = "shibuya"
"""Use the same HTML theme as the sibling projects."""
