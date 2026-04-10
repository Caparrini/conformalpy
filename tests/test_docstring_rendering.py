"""Guard against Sphinx/RST markup in docstrings that breaks Quarto rendering.

conformalpy uses Quarto + quartodoc for API docs. Sphinx-specific RST
constructs (e.g. :class:`Name`, .. math::, :cite:`key`) are not understood
by Pandoc/Quarto and render as raw text. This test ensures no RST markup
creeps back into docstrings.

Docstrings should use Pandoc markdown:
  - Math: $$...$$ (display) and $...$ (inline)
  - Cross-references: `Name` (backtick code span)
  - Citations: [@key] (Quarto/Pandoc citation syntax)
  - Admonitions: **Note:** ... (inline bold)
"""

import ast
import os
import re

import pytest

PACKAGE_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "conformalpy")

# Patterns that indicate Sphinx/RST markup in docstrings
RST_PATTERNS = [
    (r":class:`", "Use backtick `Name` instead of :class:`Name`"),
    (r":func:`", "Use backtick `name` instead of :func:`name`"),
    (r":meth:`", "Use backtick `name` instead of :meth:`name`"),
    (r":mod:`", "Use backtick `name` instead of :mod:`name`"),
    (r":attr:`", "Use backtick `name` instead of :attr:`name`"),
    (r":obj:`", "Use backtick `name` instead of :obj:`name`"),
    (r":data:`", "Use backtick `name` instead of :data:`name`"),
    (r":exc:`", "Use backtick `name` instead of :exc:`name`"),
    (r":ref:`", "Use backtick `name` instead of :ref:`name`"),
    (r":cite:`", "Use [@key] instead of :cite:`key`"),
    (r":math:`", "Use $expr$ instead of :math:`expr`"),
    (r".. math::", "Use $$...$$ instead of .. math::"),
    (r".. note::", "Use **Note:** instead of .. note::"),
    (r".. warning::", "Use **Warning:** instead of .. warning::"),
    (r".. deprecated::", "Use **Deprecated.** instead of .. deprecated::"),
]

# Regex for RST footnote-style references: .. [1] or .. [RefKey]
RST_FOOTNOTE_RE = re.compile(r"^\s*\.\. \[\w+\]", re.MULTILINE)


def _collect_docstrings():
    """Walk the package and collect all docstrings with their locations."""
    results = []
    for root, _dirs, files in os.walk(PACKAGE_DIR):
        for fname in files:
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(root, fname)
            relpath = os.path.relpath(fpath, os.path.join(PACKAGE_DIR, os.pardir))
            with open(fpath) as f:
                source = f.read()
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(
                    node,
                    (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                ):
                    continue
                ds = ast.get_docstring(node, clean=False)
                if ds:
                    name = getattr(node, "name", "<module>")
                    lineno = getattr(node, "lineno", 0)
                    results.append((relpath, name, lineno, ds))
    return results


_DOCSTRINGS = _collect_docstrings()


@pytest.mark.parametrize(
    "relpath,name,lineno,docstring",
    _DOCSTRINGS,
    ids=[f"{r}:{n}" for r, n, _, _ in _DOCSTRINGS],
)
def test_no_rst_markup_in_docstrings(relpath, name, lineno, docstring):
    """Ensure no Sphinx/RST markup appears in docstrings."""
    violations = []
    for pattern, msg in RST_PATTERNS:
        if pattern in docstring:
            violations.append(f"  {pattern!r} found — {msg}")
    if RST_FOOTNOTE_RE.search(docstring):
        violations.append(
            "  '.. [N]' RST footnote found — use numbered list or [@key] citation"
        )
    if violations:
        pytest.fail(
            f"{relpath}:{lineno} ({name}) has RST markup:\n" + "\n".join(violations)
        )
