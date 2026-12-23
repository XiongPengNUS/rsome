# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import json
import subprocess
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

project = 'RSOME'
copyright = '2026, Zhi Chen, Melvyn Sim, Peng Xiong'
author = 'Zhi Chen, Melvyn Sim, Peng Xiong'

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_nb",        # Use "nbsphinx" instead if you installed
    "sphinx_design",  # Provides grid/gutter layouts and cards nbsphinx
    "sphinx.ext.mathjax",
    "sphinxcontrib.bibtex",
]

exclude_patterns = ['_build', '**/.ipynb_checkpoints', 'Thumbs.db', '.DS_Store']

language = 'en'
html_baseurl = 'https://xiongpengnus.github.io/rsome/'

# -- Options for HTML output -------------------------------------------------
root_doc = "index"

html_theme = 'pydata_sphinx_theme'
html_sidebars = {"**": []}
html_theme_options = {
    "secondary_sidebar_items": [],
    
    "logo": {
        "text": " ",
        "image_light": "logo/logolight.png",
        "image_dark": "logo/logodark.png",
    },

    "article_header_start": [],
    "article_header_end": [],

    "navbar_start": ["navbar-logo"],
    "navbar_center": ["navbar-nav"],
    "navbar_end": ["search-button", "theme-switcher", "navbar-icon-links"],
    #"navbar_align": "content",

    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],

    "github_url": "https://github.com/XiongPengNUS/rsome"
}

html_static_path = ['_static']
#html_js_files = ["custom.js"]
html_js_files = []
html_css_files = ["custom.css"]

def last_commit_label():
    try:
        timestamp = subprocess.check_output(
            ["git", "log", "-1", "--format=%cI", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return datetime.fromisoformat(timestamp).strftime("Last commit in %b, %Y")
    except (OSError, subprocess.CalledProcessError, ValueError):
        return "Last commit date unavailable"


def pypi_release():
    """Use the first upload of the current PyPI release, in UTC."""
    try:
        with urlopen("https://pypi.org/pypi/rsome/json", timeout=10) as response:
            data = json.load(response)
        uploaded = min(datetime.fromisoformat(file["upload_time_iso_8601"])
                       for file in data["urls"])
        return data["info"]["version"], uploaded.strftime("Released on %d %b, %Y")
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        # Keep the card useful without claiming a release date we cannot verify.
        return "on PyPI", "View release details"


pypi_version, pypi_date = pypi_release()
myst_substitutions = {
    "last_commit": last_commit_label(),
    "pypi_version": pypi_version,
    "pypi_date": pypi_date,
}
myst_enable_extensions = [
    "substitution",
    "colon_fence",
    "dollarmath",
    "amsmath",
]
mathjax3_config = {
    "tex": {
        "tags": "ams",
    },
}
math_numfig = False

# BibTeX configuration
bibtex_bibfiles = ["references.bib"]

# Numerical citation style
bibtex_reference_style = "label"

suppress_warnings = [
    "bibtex.duplicate_citation",
]

# Publish saved notebook outputs without requiring solver installations.
nb_execution_mode = "off"
