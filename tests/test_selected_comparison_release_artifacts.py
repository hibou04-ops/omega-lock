# SPDX-License-Identifier: Apache-2.0
"""Run the publish workflow's archive verification against crafted distributions."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tarfile
import textwrap
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.3.15"
NAME = f"omega_lock-{VERSION}"
CORE_BYTES = b"value = 42\n"
SOURCES = {
    "src/omega_lock/__init__.py": f'__version__ = "{VERSION}"\n'.encode(),
    "src/omega_lock/core.py": CORE_BYTES,
    "src/omega_lock/audit/__init__.py": b"",
}
CORE = {"wheel": "omega_lock/core.py", "sdist": f"{NAME}/src/omega_lock/core.py"}
METADATA = {"wheel": f"{NAME}.dist-info/METADATA", "sdist": f"{NAME}/PKG-INFO"}
PACKAGE = {label: path.removesuffix("core.py") for label, path in CORE.items()}
DATA_BYTES = b'{"version": 1}\n'
DATA = {label: path + "audit/schema.json" for label, path in PACKAGE.items()}
IDENTITY = {"Name": "omega-lock", "Version": VERSION}
# The header layout that setuptools writes for this project.
HEADERS = f"""\
Metadata-Version: 2.4
Name: omega-lock
Version: {VERSION}
Summary: Audit gate for tuned candidates: stress boundaries and walk-forward validation.
Author-email: Release Test <release-test@example.invalid>
License: Apache-2.0
Project-URL: Homepage, https://example.invalid/omega-lock
Keywords: calibration,audit
Classifier: License :: OSI Approved :: Apache Software License
Requires-Python: >=3.11
Description-Content-Type: text/markdown
License-File: LICENSE
Requires-Dist: numpy>=1.24
Provides-Extra: dev
Requires-Dist: pytest>=7.0; extra == "dev"
Dynamic: license-file
"""
# Header-like README lines must neither conflict with the headers nor stand in for missing ones.
README_BODY = f"""\
# omega-lock \u2014 caf\u00e9

Name: omega-lock
Version: {VERSION}

Name: another-project
Version: 9.9.9
"""

Entry = tuple[str, bytes, str]
Archives = dict[str, list[Entry]]
ZIP_MODES = {
    "file": stat.S_IFREG | 0o644, "untyped": 0o644, "directory": stat.S_IFDIR | 0o755,
    "symlink": stat.S_IFLNK | 0o777, "fifo": stat.S_IFIFO | 0o644,
}
TAR_TYPES = {
    "file": tarfile.REGTYPE, "directory": tarfile.DIRTYPE, "symlink": tarfile.SYMTYPE,
    "hardlink": tarfile.LNKTYPE, "fifo": tarfile.FIFOTYPE, "sparse": tarfile.GNUTYPE_SPARSE,
}


# The standard-library-only steps, in workflow order: step name and script marker.
GUARDS = {
    "input": ("Resolve immutable release source", "RELEASE_INPUT_VALIDATION"),
    "identity": ("Verify distribution identity", "RELEASE_IDENTITY_VERIFICATION"),
    "source": ("Verify final distributions against immutable Git source", "RELEASE_ARTIFACT_VERIFICATION"),
}


def _workflow() -> str:
    return (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")


def _guard(guard: str) -> tuple[list[str], str]:
    """Return the interpreter arguments and the inline script of one workflow step."""
    step_name, marker = GUARDS[guard]
    step = _workflow().split(f"      - name: {step_name}\n", 1)[1].split("\n      - name: ", 1)[0]
    command, heredoc = step.split(" <<'PY'\n", 1)
    interpreter, *arguments = command.splitlines()[-1].split()
    assert interpreter == "python"
    script = textwrap.dedent(heredoc.split("          PY\n", 1)[0])
    assert script.startswith(f"# BEGIN {marker}\n")
    assert script.endswith(f"# END {marker}\n")
    return arguments, script


def _metadata(headers: str = HEADERS) -> bytes:
    return f"{headers}\n{README_BODY}".encode()


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output([
        "git", "-c", "core.autocrlf=false", "-c", "user.name=Release Test",
        "-c", "user.email=release-test@example.invalid", *args,
    ], cwd=root, text=True, encoding="utf-8", stderr=subprocess.STDOUT).strip()


def _commit_release(repo: Path, sources: dict[str, bytes]) -> tuple[Path, str]:
    for path, data in sources.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_bytes(data)
    _git(repo, "init", "--quiet", "--object-format=sha1")
    _git(repo, "add", "src")
    _git(repo, "commit", "--quiet", "-m", "release fixture")
    _git(repo, "tag", f"v{VERSION}")
    (repo / "dist").mkdir()
    return repo, _git(repo, "rev-parse", "HEAD")


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """Commit and tag the package sources once; each test writes its own archives."""
    return _commit_release(tmp_path_factory.mktemp("release"), SOURCES)


@pytest.fixture(scope="module")
def data_release(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """Commit a data file inside the package as well."""
    sources = {**SOURCES, f"src/{DATA['wheel']}": DATA_BYTES}
    return _commit_release(tmp_path_factory.mktemp("data-release"), sources)


def _archives() -> Archives:
    """Return the member layout of a correct wheel and sdist."""
    return {
        "wheel": [
            *((path.removeprefix("src/"), data, "file") for path, data in SOURCES.items()),
            (METADATA["wheel"], _metadata(), "file"),
            (f"{NAME}.dist-info/licenses/LICENSE", b"license\n", "file"),
            (f"{NAME}.dist-info/RECORD", b"", "untyped"),
        ],
        "sdist": [
            (NAME, b"", "directory"),
            (METADATA["sdist"], _metadata(), "file"),
            (f"{NAME}/tests", b"", "directory"),
            (f"{NAME}/tests/core.py", CORE_BYTES, "file"),
            (f"{NAME}/src", b"", "directory"),
            (f"{NAME}/src/omega_lock", b"", "directory"),
            (f"{NAME}/src/omega_lock/audit", b"", "directory"),
            *((f"{NAME}/{path}", data, "file") for path, data in SOURCES.items()),
            (f"{NAME}/src/omega_lock.egg-info/PKG-INFO", _metadata(), "file"),
            (f"{NAME}/src/omega_lock.egg-info/SOURCES.txt", b"", "file"),
        ],
    }


def _data_archives() -> Archives:
    archives = _archives()
    for label, path in DATA.items():
        archives[label].append((path, DATA_BYTES, "file"))
    return archives


def _without(entries: list[Entry], name: str) -> list[Entry]:
    kept = [entry for entry in entries if entry[0] != name]
    assert len(kept) == len(entries) - 1
    return kept


def _write_wheel(path: Path, entries: list[Entry]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data, kind in entries:
            info = zipfile.ZipInfo("member")
            info.filename = name  # The constructor would normalize some spellings.
            info.external_attr = ZIP_MODES[kind] << 16
            archive.writestr(info, data)


def _write_sdist(path: Path, entries: list[Entry]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, data, kind in entries:
            member = tarfile.TarInfo(name)
            member.type = TAR_TYPES[kind]
            if kind in ("file", "directory"):
                member.size = len(data)
            else:
                member.linkname = data.decode()
            archive.addfile(member, io.BytesIO(data))


def _run_guard(
    release: tuple[Path, str], guard: str, settings: dict[str, str] | None = None,
    arguments: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Feed the inline script to Python on stdin with the arguments that the workflow step uses."""
    repo, commit = release
    workflow_arguments, script = _guard(guard)
    env = {**os.environ, "REQUESTED_RELEASE_TAG": f"v{VERSION}", "REQUESTED_RELEASE_COMMIT": commit,
           "PKG_VER": VERSION, "CONTROLLER_WORKFLOW_COMMIT": "c" * 40,
           "CONTROLLER_WORKFLOW_REF": "fixture/publish.yml@refs/heads/main", **(settings or {})}
    return subprocess.run([sys.executable, *(arguments or workflow_arguments)], input=script, cwd=repo, env=env,
                          capture_output=True, text=True, encoding="utf-8", check=False)


def _verify(
    release: tuple[Path, str], archives: Archives, guard: str = "source",
) -> subprocess.CompletedProcess[str]:
    dist = release[0] / "dist"
    _write_wheel(dist / f"{NAME}-py3-none-any.whl", archives["wheel"])
    _write_sdist(dist / f"{NAME}.tar.gz", archives["sdist"])
    return _run_guard(release, guard)


def _assert_rejected(result: subprocess.CompletedProcess[str], message: str) -> None:
    assert result.returncode == 1, result.stdout
    assert result.stdout == ""
    # A deliberate refusal reports its reason instead of a traceback.
    assert message in result.stderr and "Traceback" not in result.stderr, result.stderr


def test_correct_distributions_pass_without_extraction(release: tuple[Path, str]):
    result = _verify(release, _archives())
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["source_commit"] == release[1]
    assert receipt["verified_python_files"] == len(SOURCES)
    assert set(receipt["artifact_sha256"]) == {f"{NAME}-py3-none-any.whl", f"{NAME}.tar.gz"}
    assert {path.name for path in release[0].iterdir()} == {".git", "dist", "src"}


@pytest.mark.filterwarnings("ignore:Duplicate name:UserWarning")
@pytest.mark.parametrize("position", ["first", "last"])
@pytest.mark.parametrize("data", [CORE_BYTES, b"value = 999\n"], ids=["identical", "different"])
@pytest.mark.parametrize("label", ["wheel", "sdist"])
def test_duplicate_module_path_is_rejected(release: tuple[Path, str], label: str, data: bytes, position: str):
    archives = _archives()
    archives[label].insert(0 if position == "first" else len(archives[label]), (CORE[label], data, "file"))
    _assert_rejected(_verify(release, archives), f"{label} path is duplicated: {CORE[label]!r}")


@pytest.mark.filterwarnings("ignore:Duplicate name:UserWarning")
@pytest.mark.parametrize("label", ["wheel", "sdist"])
def test_duplicate_metadata_path_is_rejected(release: tuple[Path, str], label: str):
    archives = _archives()
    archives[label].append((METADATA[label], b"Name: other\n", "file"))
    _assert_rejected(_verify(release, archives), f"{label} path is duplicated: {METADATA[label]!r}")


@pytest.mark.parametrize("label", ["wheel", "sdist"])
def test_directory_cannot_reuse_a_module_path(release: tuple[Path, str], label: str):
    archives = _archives()
    archives[label].append((CORE[label] + "/", b"", "directory"))
    _assert_rejected(_verify(release, archives), f"{label} path is duplicated: {CORE[label]!r}")


@pytest.mark.parametrize("label,alias", [
    ("wheel", "./omega_lock/core.py"),
    ("wheel", "/omega_lock/core.py"),
    ("wheel", "omega_lock//core.py"),
    ("wheel", "omega_lock/audit/../core.py"),
    ("wheel", "omega_lock\\core.py"),
    ("wheel", "omega_lock/core.py\0.txt"),
    ("sdist", f"./{NAME}/src/omega_lock/core.py"),
    ("sdist", f"/{NAME}/src/omega_lock/core.py"),
    ("sdist", f"{NAME}/src//omega_lock/core.py"),
    ("sdist", f"{NAME}/tests/../src/omega_lock/core.py"),
    ("sdist", f"{NAME}/src\\omega_lock\\core.py"),
])
def test_noncanonical_path_spelling_is_rejected(release: tuple[Path, str], label: str, alias: str):
    archives = _archives()
    archives[label].append((alias, CORE_BYTES, "file"))
    _assert_rejected(_verify(release, archives), f"{label} path spelling is not canonical: {alias!r}")


@pytest.mark.parametrize("label,name,message", [
    ("wheel", "Omega_Lock/core.py", "path is outside the distribution layout"),
    ("wheel", "startup.pth", "path is outside the distribution layout"),
    ("wheel", "omega_lock/core.PY", "Python inventory differs"),
    ("wheel", "omega_lock/extra.py", "Python inventory differs"),
    ("wheel", f"{NAME}.dist-info/extra.py", "Python inventory differs"),
    ("sdist", "src/omega_lock/core.py", "path is outside the distribution layout"),
    ("sdist", f"{NAME}/src/Omega_Lock/core.py", "Python inventory differs"),
    ("sdist", f"{NAME}/src/omega_lock/core.PY", "Python inventory differs"),
    ("sdist", f"{NAME}/src/omega_lock/extra.py", "Python inventory differs"),
])
def test_unexpected_path_is_rejected(release: tuple[Path, str], label: str, name: str, message: str):
    archives = _archives()
    archives[label].append((name, CORE_BYTES, "file"))
    _assert_rejected(_verify(release, archives), f"{label} {message}")


@pytest.mark.parametrize("label", ["wheel", "sdist"])
@pytest.mark.parametrize("as_directory", [False, True])
def test_missing_module_file_is_rejected(release: tuple[Path, str], label: str, as_directory: bool):
    archives = _archives()
    archives[label] = _without(archives[label], CORE[label])
    if as_directory:
        archives[label].append((CORE[label] + "/", b"", "directory"))
    _assert_rejected(_verify(release, archives), f"{label} Python inventory differs")


# The wheel members and the link targets carry the committed bytes, so only the type is wrong.
@pytest.mark.parametrize("label,data,kind", [
    ("wheel", CORE_BYTES, "symlink"),
    ("wheel", CORE_BYTES, "fifo"),
    ("sdist", b"../../tests/core.py", "symlink"),
    ("sdist", f"{NAME}/tests/core.py".encode(), "hardlink"),
    ("sdist", b"", "fifo"),
    ("sdist", b"", "sparse"),
])
def test_module_must_be_a_regular_file(release: tuple[Path, str], label: str, data: bytes, kind: str):
    archives = _archives()
    archives[label] = [*_without(archives[label], CORE[label]), (CORE[label], data, kind)]
    _assert_rejected(_verify(release, archives), f"{label} file type is unsupported: {CORE[label]!r}")


def test_package_directory_cannot_be_a_link(release: tuple[Path, str]):
    archives = _archives()
    archives["wheel"].append(("omega_lock", b"elsewhere", "symlink"))
    _assert_rejected(_verify(release, archives), "wheel file type is unsupported: 'omega_lock'")

    archives = _archives()
    package = f"{NAME}/src/omega_lock"
    archives["sdist"] = [*_without(archives["sdist"], package), (package, b"../tests", "symlink")]
    _assert_rejected(_verify(release, archives), f"sdist file type is unsupported: {package!r}")


@pytest.mark.parametrize("label", ["wheel", "sdist"])
@pytest.mark.parametrize("data", [b"value = 43\n", b"value = 42\r\n", b""])
def test_altered_module_bytes_are_rejected(release: tuple[Path, str], label: str, data: bytes):
    archives = _archives()
    archives[label] = [*_without(archives[label], CORE[label]), (CORE[label], data, "file")]
    _assert_rejected(_verify(release, archives), f"{label} source bytes differ: {CORE[label]}")


def test_ordinary_layout_variations_pass(release: tuple[Path, str]):
    archives = _archives()
    archives["wheel"] += [
        ("omega_lock/", b"", "directory"),
        ("omega_lock/audit/", b"", "directory"),
        (f"{NAME}.dist-info/entry_points.txt", b"", "file"),
    ]
    archives["sdist"] = [
        *(entry for entry in archives["sdist"] if entry[2] != "directory"),
        (f"{NAME}/README.md", b"readme\n", "file"),
        (f"{NAME}/docs/readme.md", b"guide\n", "file"),
        (f"{NAME}/tests/fixtures/data.json", b"{}\n", "file"),
    ]
    result = _verify(release, archives)
    assert result.returncode == 0, result.stderr


def test_committed_data_file_passes(data_release: tuple[Path, str]):
    result = _verify(data_release, _data_archives())
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["verified_python_files"] == len(SOURCES)
    assert receipt["verified_package_files"] == len(SOURCES) + 1


@pytest.mark.parametrize("label", ["wheel", "sdist"])
@pytest.mark.parametrize("replacement", [
    [], [("schema.JSON", DATA_BYTES, "file")], [("schema.json/", b"", "directory")],
], ids=["absent", "respelled", "directory"])
def test_missing_data_file_is_rejected(data_release: tuple[Path, str], label: str, replacement: list[Entry]):
    archives = _data_archives()
    archives[label] = [
        *_without(archives[label], DATA[label]),
        *((f"{PACKAGE[label]}audit/{name}", data, kind) for name, data, kind in replacement),
    ]
    _assert_rejected(_verify(data_release, archives), f"{label} package inventory differs from Git commit")


@pytest.mark.parametrize("label", ["wheel", "sdist"])
@pytest.mark.parametrize("data", [b'{"version": 2}\n', b'{"version": 1}\r\n', b""])
def test_altered_data_bytes_are_rejected(data_release: tuple[Path, str], label: str, data: bytes):
    archives = _data_archives()
    archives[label] = [*_without(archives[label], DATA[label]), (DATA[label], data, "file")]
    _assert_rejected(_verify(data_release, archives), f"{label} source bytes differ: {DATA[label]}")


@pytest.mark.parametrize("label", ["wheel", "sdist"])
@pytest.mark.parametrize("name,kind", [
    ("py.typed", "file"),
    ("audit/schema.json", "file"),
    ("_speedups.abi3.so", "file"),
    ("core.cp311-win_amd64.pyd", "file"),
    ("core.pyc", "file"),
    ("__pycache__/core.cpython-311.pyc", "file"),
    ("__pycache__/", "directory"),
    ("audit/data/", "directory"),
])
def test_uncommitted_package_entry_is_rejected(release: tuple[Path, str], label: str, name: str, kind: str):
    archives = _archives()
    archives[label].append((PACKAGE[label] + name, b"", kind))
    _assert_rejected(_verify(release, archives), f"{label} package inventory differs from Git commit")


@pytest.mark.parametrize("position", ["first", "last"])
@pytest.mark.parametrize("label,name,existing", [
    ("wheel", f"{NAME}.dist-info/metadata", METADATA["wheel"]),
    ("wheel", f"{NAME}.dist-info/Licenses/NOTICE", f"{NAME}.dist-info/licenses"),
    ("wheel", "omega_lock/Audit/", "omega_lock/audit"),
    ("wheel", "omega_lock/AUDIT/notes.txt", "omega_lock/audit"),
    ("wheel", "omega_lock/Core.py/notes.txt", CORE["wheel"]),
    ("sdist", f"{NAME}/pkg-info", METADATA["sdist"]),
    ("sdist", f"{NAME}/Tests/notes.txt", f"{NAME}/tests"),
    ("sdist", f"{NAME}/TESTS/", f"{NAME}/tests"),
    ("sdist", f"{NAME}/SRC/notes.txt", f"{NAME}/src"),
    ("sdist", f"{NAME}/src/omega_lock/Audit/", f"{NAME}/src/omega_lock/audit"),
])
def test_case_equivalent_path_is_rejected(
    release: tuple[Path, str], label: str, name: str, existing: str, position: str,
):
    archives = _archives()
    entry = (name, b"", "directory" if name.endswith("/") else "file")
    archives[label].insert(0 if position == "first" else len(archives[label]), entry)
    # The report does not depend on the archive order.
    first, second = sorted((existing, name[:len(existing)]))
    _assert_rejected(_verify(release, archives), f"{label} paths differ only by case: {first!r} and {second!r}")


@pytest.mark.parametrize("position", ["first", "last"])
@pytest.mark.parametrize("label,name,conflict", [
    ("wheel", "omega_lock", "omega_lock"),
    ("wheel", "omega_lock/audit", "omega_lock/audit"),
    ("wheel", f"{CORE['wheel']}/notes.txt", CORE["wheel"]),
    ("wheel", f"{CORE['wheel']}/data/", CORE["wheel"]),
    ("wheel", f"{NAME}.dist-info/licenses", f"{NAME}.dist-info/licenses"),
    ("wheel", f"{METADATA['wheel']}/notes.txt", METADATA["wheel"]),
    ("sdist", NAME, NAME),
    ("sdist", f"{NAME}/tests", f"{NAME}/tests"),
    ("sdist", f"{NAME}/src/omega_lock/audit", f"{NAME}/src/omega_lock/audit"),
    ("sdist", f"{CORE['sdist']}/notes.txt", CORE["sdist"]),
    ("sdist", f"{METADATA['sdist']}/data/", METADATA["sdist"]),
])
def test_path_cannot_be_both_file_and_directory(
    release: tuple[Path, str], label: str, name: str, conflict: str, position: str,
):
    archives = _archives()
    # Without explicit directory entries, only the implied parents reveal the conflict.
    archives[label] = [entry for entry in archives[label] if entry[2] != "directory"]
    entry = (name, b"", "directory" if name.endswith("/") else "file")
    archives[label].insert(0 if position == "first" else len(archives[label]), entry)
    _assert_rejected(_verify(release, archives), f"{label} path is both a file and a directory: {conflict!r}")


@pytest.mark.parametrize("label,alias", [
    ("wheel", f"{METADATA['wheel']}."),
    ("wheel", f"{METADATA['wheel']} "),
    ("wheel", f"{METADATA['wheel']}:stream"),
    ("wheel", f"{NAME}.dist-info/licenses/caf\u00e9.txt"),
    ("sdist", f"{METADATA['sdist']}."),
    ("sdist", f"{NAME}/tests./core.txt"),
    ("sdist", f"{NAME}/PKG-IN~1"),
    ("sdist", f"{NAME}/docs/cafe\u0301.md"),
])
def test_nonportable_path_spelling_is_rejected(release: tuple[Path, str], label: str, alias: str):
    archives = _archives()
    archives[label].append((alias, b"", "file"))
    _assert_rejected(_verify(release, archives), f"{label} path spelling is not canonical: {alias!a}")


@pytest.mark.parametrize("label,name,data,kind", [
    ("wheel", f"{NAME}.dist-info/licenses/NOTICE", b"LICENSE", "symlink"),
    ("sdist", f"{NAME}/docs", b"tests", "symlink"),
    ("sdist", f"{NAME}/README.md", METADATA["sdist"].encode(), "hardlink"),
    # A directory entry must not carry bytes of its own.
    ("wheel", "omega_lock/audit/", b"\0", "directory"),
    ("sdist", f"{NAME}/docs/", b"\0", "directory"),
])
def test_nonregular_entry_is_rejected_anywhere(
    release: tuple[Path, str], label: str, name: str, data: bytes, kind: str,
):
    archives = _archives()
    archives[label].append((name, data, kind))
    _assert_rejected(_verify(release, archives), f"{label} file type is unsupported: {name.removesuffix('/')!r}")


def test_guards_run_isolated_and_in_order_before_publication():
    for guard in GUARDS:
        assert _guard(guard)[0] == ["-I", "-S", "-"]
    workflow = _workflow()
    steps = [*(name for name, _ in GUARDS.values()), "Publish package distributions to PyPI"]
    positions = [workflow.index(f"      - name: {name}\n") for name in steps]
    assert positions == sorted(positions)


@pytest.mark.parametrize("guard", GUARDS)
def test_local_modules_cannot_replace_the_standard_library(tmp_path: Path, guard: str):
    release = _commit_release(tmp_path / "release", SOURCES)
    python_path = tmp_path / "python-path"
    python_path.mkdir()
    for directory in (release[0], python_path):
        for module in ("email", "json", "tarfile", "zipfile"):
            (directory / f"{module}.py").write_text('raise RuntimeError("must not shadow")\n', encoding="utf-8")
    _write_wheel(release[0] / "dist" / f"{NAME}-py3-none-any.whl", _archives()["wheel"])
    _write_sdist(release[0] / "dist" / f"{NAME}.tar.gz", _archives()["sdist"])
    settings = {"PYTHONPATH": str(python_path), "GITHUB_OUTPUT": str(tmp_path / "github-output.txt")}

    result = _run_guard(release, guard, settings)
    assert result.returncode == 0, result.stderr
    # Without the workflow's flags the same script does import the local files.
    control = _run_guard(release, guard, settings, arguments=["-"])
    assert control.returncode == 1 and "must not shadow" in control.stderr, control.stderr


def _with_metadata(label: str, *entries: Entry) -> Archives:
    """Replace the metadata file of one correct archive with the given entries."""
    archives = _archives()
    archives[label] = [*_without(archives[label], METADATA[label]), *entries]
    return archives


def _with_header(label: str, field: str, replacement: str) -> Archives:
    """Replace the Name or Version header line of one correct archive."""
    line = f"\n{field}: {IDENTITY[field]}\n"
    assert HEADERS.count(line) == 1
    data = _metadata(HEADERS.replace(line, "\n" + replacement))
    return _with_metadata(label, (METADATA[label], data, "file"))


def test_correct_identity_passes(release: tuple[Path, str]):
    result = _verify(release, _archives(), "identity")
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"verified distribution identity: omega-lock {VERSION}\n"


def test_project_build_passes_the_distribution_guards(tmp_path: Path):
    package = ROOT / "src/omega_lock"
    sources = {path.relative_to(ROOT).as_posix(): path.read_bytes() for path in package.rglob("*.py")}
    release = _commit_release(tmp_path / "release", sources)
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        (release[0] / name).write_bytes((ROOT / name).read_bytes())
    build = subprocess.run([sys.executable, "-m", "build"], cwd=release[0], capture_output=True, check=False)
    if build.returncode != 0:
        output = (build.stdout + build.stderr).decode("utf-8", errors="replace")
        pytest.skip(f"the project cannot be built in this environment:\n{output[-1500:]}")
    for guard in ("identity", "source"):
        result = _run_guard(release, guard)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("label", ["wheel", "sdist"])
@pytest.mark.parametrize("field,replacement", [
    ("Name", "Name: another-project\n"),
    ("Name", "Name: omega-lock-extra\n"),
    ("Name", "Name: omega_lock\n"),
    ("Name", "Name:\n"),
    ("Name", "Name: omega-lock\n extra\n"),
    ("Name", ""),
    ("Name", "Name: omega-lock\nName: omega-lock\n"),
    ("Name", "Name: omega-lock\nname: another-project\n"),
    ("Version", "Version: 0.3.14\n"),
    ("Version", f"Version: {VERSION}0\n"),
    ("Version", f"Version: {VERSION}.dev0\n"),
    ("Version", ""),
    ("Version", f"Version: {VERSION}\nVersion: 0.3.14\n"),
    ("Version", f"VERSION: {VERSION}\nVersion: {VERSION}\n"),
])
def test_identity_header_must_match_exactly_once(
    release: tuple[Path, str], label: str, field: str, replacement: str,
):
    result = _verify(release, _with_header(label, field, replacement), "identity")
    _assert_rejected(result, f"{label} metadata must declare exactly one {field}: {IDENTITY[field]}")


@pytest.mark.parametrize("label", ["wheel", "sdist"])
@pytest.mark.parametrize("headers", [
    HEADERS.replace("\nName: ", "\nName : "),
    HEADERS + "not a header\n",
    HEADERS + ": no field name\n",
    " folded\n" + HEADERS,
], ids=["space-before-colon", "no-colon", "no-field-name", "leading-continuation"])
def test_malformed_metadata_headers_are_rejected(release: tuple[Path, str], label: str, headers: str):
    archives = _with_metadata(label, (METADATA[label], _metadata(headers), "file"))
    _assert_rejected(_verify(release, archives, "identity"), f"{label} metadata headers are malformed")


@pytest.mark.parametrize("label", ["wheel", "sdist"])
def test_metadata_size_is_bounded(release: tuple[Path, str], label: str):
    limit = 1024 * 1024
    data = _metadata().ljust(limit, b"\n")
    archives = _with_metadata(label, (METADATA[label], data, "file"))
    result = _verify(release, archives, "identity")
    assert result.returncode == 0, result.stderr
    archives = _with_metadata(label, (METADATA[label], data + b"\n", "file"))
    _assert_rejected(_verify(release, archives, "identity"), f"{label} metadata is too large")


@pytest.mark.filterwarnings("ignore:Duplicate name:UserWarning")
@pytest.mark.parametrize("keep_original", [False, True])
@pytest.mark.parametrize("label,name,kind", [
    ("wheel", f"{NAME}.dist-info/metadata", "file"),
    ("wheel", f"omega-lock-{VERSION}.dist-info/METADATA", "file"),
    ("wheel", "omega_lock-0.3.14.dist-info/METADATA", "file"),
    ("wheel", METADATA["wheel"], "symlink"),
    ("sdist", f"{NAME}/pkg-info", "file"),
    ("sdist", f"omega-lock-{VERSION}/PKG-INFO", "file"),
    ("sdist", "omega_lock-0.3.14/PKG-INFO", "file"),
    ("sdist", METADATA["sdist"], "symlink"),
    ("sdist", METADATA["sdist"], "directory"),
])
def test_metadata_must_have_one_exact_location(
    release: tuple[Path, str], label: str, name: str, kind: str, keep_original: bool,
):
    entry = (name, _metadata() if kind == "file" else b"", kind)
    original = [(METADATA[label], _metadata(), "file")] if keep_original else []
    result = _verify(release, _with_metadata(label, *original, entry), "identity")
    _assert_rejected(result, f"{label} must contain exactly one regular metadata file: {METADATA[label]!r}")


@pytest.mark.parametrize("label", ["wheel", "sdist"])
def test_nested_metadata_cannot_replace_a_missing_file(release: tuple[Path, str], label: str):
    nested = METADATA[label].replace("/", "/licenses/")
    archives = _with_metadata(label, (nested, _metadata(), "file"))
    result = _verify(release, archives, "identity")
    _assert_rejected(result, f"{label} must contain exactly one regular metadata file: {METADATA[label]!r}")


@pytest.mark.filterwarnings("ignore:Duplicate name:UserWarning")
@pytest.mark.parametrize("label", ["wheel", "sdist"])
def test_duplicate_metadata_file_has_no_single_identity(release: tuple[Path, str], label: str):
    entry = (METADATA[label], _metadata(), "file")
    result = _verify(release, _with_metadata(label, entry, entry), "identity")
    _assert_rejected(result, f"{label} must contain exactly one regular metadata file: {METADATA[label]!r}")


def test_identity_version_is_bound_to_the_release_tag(release: tuple[Path, str]):
    result = _run_guard(release, "identity", {"PKG_VER": "0.3.14"})
    _assert_rejected(result, "tag and package version mismatch")


@pytest.mark.parametrize("guard", ["identity", "source"])
def test_missing_distributions_are_rejected(tmp_path: Path, guard: str):
    release = _commit_release(tmp_path / "release", SOURCES)
    _assert_rejected(_run_guard(release, guard), "unexpected or missing distribution files")
