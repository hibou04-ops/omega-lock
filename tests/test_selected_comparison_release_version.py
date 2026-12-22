# SPDX-License-Identifier: Apache-2.0
"""Run the publish workflow's version comparison against altered package sources."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.3.15"
PLAIN = f'__version__ = "{VERSION}"\n'


def _verify_step() -> str:
    workflow = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    return workflow.split("      - name: Verify version\n", 1)[1].split("\n      - name: ", 1)[0]


def _run_guard(cwd: Path) -> subprocess.CompletedProcess[str]:
    """Feed the inline script to Python on stdin, as the workflow step does."""
    script = textwrap.dedent(_verify_step().split("<<'PY'\n", 1)[1].split("          PY\n", 1)[0])
    return subprocess.run([sys.executable, "-I", "-"], input=script, cwd=cwd,
                          capture_output=True, text=True, encoding="utf-8", check=False)


def _project(root: Path, init_source: str, version: str = VERSION) -> None:
    package = root / "src/omega_lock"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(init_source, encoding="utf-8")
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "omega-lock"\nversion = "{version}"\n', encoding="utf-8")


def test_step_runs_an_isolated_quoted_heredoc_before_exporting_the_version():
    step = _verify_step()
    assert step.count("python -I - <<'PY'\n") == 1
    assert "grep" not in step
    assert step.index("# END RELEASE_VERSION_VERIFICATION") < step.index('>> "$GITHUB_ENV"')


def test_repository_version_passes():
    result = _run_guard(ROOT)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("version", [VERSION, "1.20.3"])
def test_matching_version_passes_without_running_project_code(tmp_path: Path, version: str):
    _project(tmp_path, (
        '"""Package docstring."""\n'
        'raise RuntimeError("package code must not run")\n'
        f'__version__ = "{version}"\n'
        "release = __version__\n"
    ), version)
    for name in ("ast.py", "tomllib.py"):
        (tmp_path / name).write_text('raise RuntimeError("must not shadow")\n', encoding="utf-8")
    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"verified __version__: {version}\n"


@pytest.mark.parametrize("init_source", [
    # The first three satisfy the unescaped pattern "0.3.15".
    '__version__ = "0.3a15"\n',
    '__version__ = "0x3x15"\n',
    '__version__ = "0.3-15"\n',
    '__version__ = "0.3.14"\n',
    '__version__ = "0.3.150"\n',
    '__version__ = "0.3.15 "\n',
    '__version__ = "0.3a15"  # "0.3.15"\n',
    'VERSION = "0.3.15"\n__version__ = "0.3a15"\n',
    'VERSION = "0.3.15"\n__version__ = VERSION\n',
    '__version__ = str("0.3.15")\n',
    '__version__ = "0.3" + ".15"\n',
    '__version__ = f"0.3.15"\n',
    '__version__ = b"0.3.15"\n',
    '__version__ = ("0.3.15",)\n',
    "__version__ = None\n",
])
def test_value_must_be_the_exact_string_literal(tmp_path: Path, init_source: str):
    _project(tmp_path, init_source)
    result = _run_guard(tmp_path)
    assert result.returncode == 1
    assert "must be a string literal equal to the pyproject version" in result.stderr


@pytest.mark.parametrize("init_source", [
    "",
    f"# {PLAIN}",
    f"'''{PLAIN}'''\n",
    'VERSION = "0.3.15"\n',
    'if True:\n    __version__ = "0.3.15"\n',
    '__version__: str = "0.3.15"\n',
    '__version__ = VERSION = "0.3.15"\n',
    '__version__, build = "0.3.15", 1\n',
    PLAIN + PLAIN,
    PLAIN + '__version__ = "0.3a15"\n',
    PLAIN + 'if True:\n    __version__ = "0.3a15"\n',
    PLAIN + '__version__ += ".dev0"\n',
    PLAIN + '(__version__ := "0.3a15")\n',
    PLAIN + "del __version__\n",
    PLAIN + "from omega_lock.core import __version__\n",
    PLAIN + "from omega_lock.core import *\n",
    PLAIN + "import omega_lock.core as __version__\n",
    PLAIN + "def __version__(): ...\n",
    PLAIN + "match 1:\n    case __version__: ...\n",
    PLAIN + "match {}:\n    case {**__version__}: ...\n",
])
def test_version_must_be_bound_once_at_top_level(tmp_path: Path, init_source: str):
    _project(tmp_path, init_source)
    result = _run_guard(tmp_path)
    assert result.returncode == 1
    assert "must bind __version__ exactly once" in result.stderr


@pytest.mark.parametrize("statement", [
    "import __version__\n",
    "import __version__.sub\n",
    "import os, __version__.sub.leaf\n",
    "import __version__.sub as __version__\n",
    "import os.path as __version__\n",
    "from vendor import release as __version__\n",
    "if True:\n    import __version__.sub\n",
    "try:\n    import __version__.sub\nexcept ImportError:\n    pass\n",
])
@pytest.mark.parametrize("assignment_first", [True, False])
def test_import_that_binds_version_conflicts_with_the_assignment(
    tmp_path: Path, statement: str, assignment_first: bool,
):
    _project(tmp_path, PLAIN + statement if assignment_first else statement + PLAIN)
    result = _run_guard(tmp_path)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "must bind __version__ exactly once" in result.stderr


@pytest.mark.parametrize("statement", [
    "import os.path\n",
    "import vendor.__version__\n",
    "import __version__s.sub\n",
    "import __version__ as version_data\n",
    "import __version__.sub as version_data\n",
    "from __version__ import sub\n",
    "from vendor.__version__ import release\n",
    "from vendor import __version__ as vendor_version\n",
])
def test_import_that_binds_another_name_is_allowed(tmp_path: Path, statement: str):
    _project(tmp_path, statement + PLAIN + statement)
    result = _run_guard(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"verified __version__: {VERSION}\n"


# Shell command substitution would strip the trailing newline before the tag check.
@pytest.mark.parametrize("version", ["0.3a15", "0.3.15 ", r"0.3.15\n", ""])
def test_pyproject_version_must_have_the_release_tag_form(tmp_path: Path, version: str):
    _project(tmp_path, f'__version__ = "{version}"\n', version)
    result = _run_guard(tmp_path)
    assert result.returncode == 1
    assert "pyproject version must be X.Y.Z" in result.stderr
