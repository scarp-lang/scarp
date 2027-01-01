"""Verify native release assets against an exact version and source commit."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess
import tarfile
import zipfile

EXTERNAL_DOCS_VERSIONS = {"0.0.5-alpha.2", "0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13", "0.0.6-alpha.14", "0.0.6-alpha.15", "0.0.6-alpha.16", "0.0.6-alpha.17", "0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3"}
DOCUMENTATION_REPOSITORY = "https://github.com/scarp-lang/scarp-docs"
METADATA_SOURCE = ".github/release-metadata.json"
METADATA_MEMBER = "RELEASE-METADATA.json"


def package_coverage_version(version):
    """Share alpha.3 coverage without changing archive identity or provenance."""
    return "0.0.8-alpha.3" if version in {"0.0.8-alpha.4", "0.0.8-alpha.5", "0.0.8-alpha.6", "0.0.8-alpha.7", "0.0.8-alpha.8", "0.0.8-alpha.9", "0.0.8-alpha.10", "0.0.9-alpha.1", "0.0.9-alpha.2", "0.0.9-alpha.3", "0.0.9-alpha.4", "0.0.9-alpha.5", "0.0.9-alpha.6", "0.0.10-alpha.1"} else version


def validate_release_metadata(data, version):
    metadata = json.loads(data)
    if (not isinstance(metadata, dict)
            or set(metadata) != {"schema_version", "version", "documentation_repository"}
            or type(metadata["schema_version"]) is not int or metadata["schema_version"] != 1
            or metadata["version"] != version
            or metadata["documentation_repository"] != DOCUMENTATION_REPOSITORY):
        raise ValueError("invalid release metadata schema, version or documentation repository")
    return metadata


def release_notes_at(source_directory, commit, version):
    coverage_version = package_coverage_version(version)
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("expected the full release commit")
    path = METADATA_SOURCE if coverage_version in EXTERNAL_DOCS_VERSIONS else f"docs/releases/v{version}.md"
    data = subprocess.check_output(["git", "-C", str(source_directory), "show", f"{commit}:{path}"], text=True, encoding="utf-8")
    if coverage_version not in EXTERNAL_DOCS_VERSIONS:
        return data
    metadata = validate_release_metadata(data, version)
    if coverage_version in ("0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13", "0.0.6-alpha.14", "0.0.6-alpha.15", "0.0.6-alpha.16", "0.0.6-alpha.17", "0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3"):
        # Read the reviewed notes from the exact approved source commit. Unlike
        # earlier metadata-only releases, alpha.4 carries a real feature/limit
        # inventory and must not render notes from a moving checkout.
        # Candidate guides deliberately remain unpublished. The publisher
        # reads separately reviewed public-facing notes from the SAME
        # immutable source commit, never from a moving checkout.
        notes_path = (
            f"docs/releases/v{version}-publication.md"
            if coverage_version in ("0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13", "0.0.6-alpha.14", "0.0.6-alpha.15", "0.0.6-alpha.16", "0.0.6-alpha.17", "0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3")
            else f"docs/releases/v{version}.md"
        )
        notes = subprocess.check_output(
            ["git", "-C", str(source_directory), "show", f"{commit}:{notes_path}"],
            text=True, encoding="utf-8",
        ).rstrip()
        if coverage_version in ("0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13", "0.0.6-alpha.14", "0.0.6-alpha.15", "0.0.6-alpha.16", "0.0.6-alpha.17", "0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3"):
            if (
                not notes.startswith(f"# Scarp v{version} — prerelease\n")
                or any(phrase in notes.lower() for phrase in (
                    "not a published github release",
                    "source candidate under validation",
                    "do not authorize a tag",
                    "status: preparation only",
                ))
            ):
                raise ValueError("publication notes contain candidate-only status")
        return (f"{notes}\n\nSource commit: `{commit}`\n\n"
                f"[Scarp documentation]({metadata['documentation_repository']})\n")
    return (f"Scarp v{version}\n\nSource commit: `{commit}`\n\n"
            f"[Scarp documentation]({metadata['documentation_repository']})\n")


def verify_source_members(read_member, root, source_files):
    for name, expected in source_files.items():
        data = read_member(root + "/" + name)
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if digest != expected:
            raise ValueError(f"package source differs from release commit: {name}")


def source_files_at(source_directory, commit):
    result = subprocess.run(
        ["git", "-C", str(source_directory), "ls-tree", "-rz", commit, "--",
         "LICENSE", "README.md", "CHANGELOG.md", "CONTRIBUTING.md", "docs", "examples", METADATA_SOURCE],
        check=True, stdout=subprocess.PIPE,
    )
    files = {}
    for record in result.stdout.split(b"\0"):
        if record:
            metadata, name = record.decode("utf-8").split("\t", 1)
            mode, kind, digest = metadata.split()
            if kind != "blob" or mode not in ("100644", "100755"):
                raise ValueError(f"unsupported packaged source entry: {name}")
            files[METADATA_MEMBER if name == METADATA_SOURCE else name] = digest
    if "README.md" not in files or "LICENSE" not in files:
        raise ValueError("release source tree is missing root documentation")
    return files


def validate_archive_inventory(members, root, executable, source_files):
    """Reject duplicate, unsafe, non-file entries and unexpected release payloads.

    Archive entries are (name, kind) pairs where kind is file, dir or other.
    An exact source manifest makes the archive inventory closed: besides the
    binary and BUILD-INFO, only the approved source files and parent dirs may
    be present. Older standalone verification without a source directory still
    applies all path and entry-type safety checks.
    """
    expected_files = set(source_files) | {executable, "BUILD-INFO.txt"}
    expected_dirs = {root}
    for member in expected_files:
        parts = member.split("/")
        for position in range(1, len(parts)):
            expected_dirs.add(root + "/" + "/".join(parts[:position]))
    seen = set()
    actual_files = set()
    for member, kind in members:
        if not isinstance(member, str) or not member or "\\" in member or member.startswith("/"):
            raise ValueError(f"unsafe archive member: {member!r}")
        normalized = member.rstrip("/")
        if not normalized or any(part in ("", ".", "..") for part in normalized.split("/")):
            raise ValueError(f"unsafe archive member: {member!r}")
        if normalized != root and not normalized.startswith(root + "/"):
            raise ValueError(f"archive member outside package root: {member!r}")
        if normalized in seen:
            raise ValueError(f"duplicate archive member: {member!r}")
        seen.add(normalized)
        if kind not in ("file", "dir"):
            raise ValueError(f"non-regular archive member: {member!r}")
        if normalized == root:
            if kind != "dir":
                raise ValueError("package root is not a directory")
            continue
        relative = normalized[len(root) + 1:]
        if kind == "dir":
            if source_files and normalized not in expected_dirs:
                raise ValueError(f"unexpected archive directory: {member!r}")
        else:
            if member.endswith("/"):
                raise ValueError(f"archive file has directory syntax: {member!r}")
            actual_files.add(relative)
    if source_files:
        missing = sorted(expected_files - actual_files)
        unexpected = sorted(actual_files - expected_files)
        if missing or unexpected:
            raise ValueError(
                f"release archive inventory differs: missing={missing[:5]}, "
                f"unexpected={unexpected[:5]}"
            )


def zip_archive_members(package):
    for entry in package.infolist():
        unix_mode = stat.S_IFMT(entry.external_attr >> 16) if entry.create_system == 3 else 0
        kind = "dir" if entry.is_dir() else "file"
        if unix_mode not in (0, stat.S_IFDIR if kind == "dir" else stat.S_IFREG):
            kind = "other"
        yield entry.filename, kind


def tar_archive_members(package):
    for entry in package.getmembers():
        kind = "dir" if entry.isdir() else "file" if entry.isfile() else "other"
        yield entry.name, kind


def verify(directory, version, commit, source_directory=None):
    coverage_version = package_coverage_version(version)
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?", version):
        raise ValueError("expected a three-part package version")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("expected the full release commit")
    if coverage_version in ("0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") and source_directory is None:
        raise ValueError(f"{version} archive verification requires the exact Git source directory")
    source_files = source_files_at(source_directory, commit) if source_directory is not None else {}
    # Historical release tests supply deliberately partial source manifests to
    # verify selected blob digests. Preserve those older contracts while making
    # alpha.18+ archives a closed inventory against their complete Git source.
    inventory_source_files = source_files if coverage_version in ("0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else {}
    checksums = []
    for target, extension in (
        ("x86_64-pc-windows-msvc", ".zip"),
        ("x86_64-unknown-linux-gnu", ".tar.gz"),
        ("aarch64-apple-darwin", ".tar.gz"),
    ):
        root = f"scarp-{version}-{target}"
        name = root + extension
        matches = list(directory.rglob(name))
        if len(matches) != 1:
            raise ValueError(f"expected exactly one {name}")
        archive = matches[0]
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        checksum = f"{digest}  {name}\n"
        if archive.with_name(name + ".sha256").read_text().strip() != checksum.strip():
            raise ValueError(f"checksum mismatch: {name}")
        metadata = None
        if extension == ".zip":
            with zipfile.ZipFile(archive) as package:
                validate_archive_inventory(zip_archive_members(package), root, "scarp.exe", inventory_source_files)
                paths = set(package.namelist())
                record = package.read(root + "/BUILD-INFO.txt")
                verify_source_members(package.read, root, source_files)
                if root + "/" + METADATA_MEMBER in paths:
                    metadata = package.read(root + "/" + METADATA_MEMBER)
        else:
            with tarfile.open(archive, "r:gz") as package:
                validate_archive_inventory(tar_archive_members(package), root, "scarp", inventory_source_files)
                paths = set(package.getnames())
                stream = package.extractfile(root + "/BUILD-INFO.txt")
                if stream is None:
                    raise ValueError(f"missing build record: {name}")
                record = stream.read()
                if not package.getmember(root + "/scarp").mode & 0o111:
                    raise ValueError(f"missing executable permission: {name}")
                def read_member(name):
                    member = package.getmember(name)
                    if not member.isfile():
                        raise ValueError(f"packaged source is not a regular file: {name}")
                    return package.extractfile(member).read()
                verify_source_members(read_member, root, source_files)
                if root + "/" + METADATA_MEMBER in paths:
                    metadata = read_member(root + "/" + METADATA_MEMBER)
        if coverage_version in EXTERNAL_DOCS_VERSIONS:
            if metadata is None:
                raise ValueError(f"{name}: missing {METADATA_MEMBER}")
            validate_release_metadata(metadata, version)
        fields = dict(line.split("=", 1) for line in record.decode("utf-8").splitlines())
        for key, expected in (
            ("version", version), ("target", target),
            ("commit", commit), ("working_tree", "clean"),
        ):
            if fields.get(key) != expected:
                raise ValueError(f"{name}: unexpected {key}: {fields.get(key)}")
        if not fields.get("compiler", "").startswith("rustc "):
            raise ValueError(f"missing compiler record: {name}")
        executable = "scarp.exe" if extension == ".zip" else "scarp"
        # Current packages carry forward the assets introduced in alpha.13.
        contract_version = "0.0.6-alpha.13" if coverage_version in ("0.0.6-alpha.14", "0.0.6-alpha.15", "0.0.6-alpha.16", "0.0.6-alpha.17", "0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else version
        iteration_examples = (
            "examples/loops.srp", "examples/loops.stdout",
            "examples/repeat.srp", "examples/repeat.stdout",
            "examples/control_escapes.srp", "examples/control_escapes.stdout",
        ) if (contract_version.startswith("0.0.3-") or contract_version in ("0.0.4-dev", "0.0.4-alpha.1", "0.0.4-alpha.2", "0.0.4-alpha.3", "0.0.4-alpha.4", "0.0.5-alpha.1", "0.0.5-alpha.2", "0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13")) else ()
        syntax_migration_files = (
            "examples/output.srp", "examples/output.stdout",
            "docs/output.md", "docs/syntax-migration.md",
        ) if contract_version in ("0.0.3-beta.2", "0.0.3-beta.3", "0.0.4-dev", "0.0.4-alpha.1", "0.0.4-alpha.2", "0.0.4-alpha.3", "0.0.4-alpha.4", "0.0.5-alpha.1", "0.0.5-alpha.2", "0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        function_files = (
            "docs/functions.md", "examples/functions.srp", "examples/functions.stdout",
            "examples/function_contracts.srp", "examples/function_contracts.stdout",
            "examples/function_recursion.srp", "examples/function_recursion.stdout",
            "docs/budgets.md", "docs/reference/cli.md", "docs/embedding.md",
        ) if contract_version in ("0.0.3-beta.3", "0.0.4-dev", "0.0.4-alpha.1", "0.0.4-alpha.2", "0.0.4-alpha.3", "0.0.4-alpha.4", "0.0.5-alpha.1", "0.0.5-alpha.2", "0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        float_files = (
            "docs/floats.md", "examples/float_refinement.srp", "examples/float_refinement.stdout",
            "examples/float_smoothing.srp", "examples/float_smoothing.stdout",
        ) if contract_version in ("0.0.4-alpha.1", "0.0.4-alpha.2", "0.0.4-alpha.3", "0.0.4-alpha.4", "0.0.5-alpha.1", "0.0.5-alpha.2", "0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        vector_files = (
            "docs/vectors.md", "examples/vectors.srp", "examples/vectors.stdout",
            "examples/vector_probabilities.srp", "examples/vector_probabilities.stdout",
            "examples/coefficient_fit.srp", "examples/coefficient_fit.stdout",
        ) if contract_version in ("0.0.4-alpha.2", "0.0.4-alpha.3", "0.0.4-alpha.4", "0.0.5-alpha.1", "0.0.5-alpha.2", "0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha3_files = (
            "examples/scaled_norm.srp", "examples/scaled_norm.stdout",
            "examples/terminal_recursion.srp", "examples/terminal_recursion.stdout",
            "examples/vector_allocation.srp", "examples/vector_allocation.stdout",
        ) if contract_version in ("0.0.4-alpha.3", "0.0.4-alpha.4", "0.0.5-alpha.1", "0.0.5-alpha.2", "0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha4_files = (
            "docs/tiles.md", "docs/memory-lifetimes.md",
            "docs/architecture.md", "docs/testing.md",
            *(f"examples/{name}.{extension}" for name in (
                "matrix_inference", "linear_transform", "matrix_classification",
                "matrix_probabilities", "matrix_targets", "matrix_forward", "tile_windows",
                "vector_windows", "classification_training", "logit_loss", "log_space", "score_selection",
            ) for extension in ("srp", "stdout")),
        ) if contract_version in ("0.0.4-alpha.4", "0.0.5-alpha.1", "0.0.5-alpha.2", "0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        module_files = (
            "docs/modules.md", "docs/tutorials/modules.md", "docs/proposals/0029-source-modules.md",
            "examples/module_demo.srp", "examples/module_demo.stdout",
            "examples/modules/linear.srp", "examples/modules/settings.srp",
        ) if contract_version in ("0.0.5-alpha.1", "0.0.5-alpha.2", "0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha2_files = (
            *(f"examples/{example}.{extension}" for example in (
                "module_inspection", "constant_expressions", "typed_declarations",
                "scalar_conversions", "unicode_text", "inspection_json",
                "integer_collections", "bit_fields", "numerical_kernels", "collection_module",
            ) for extension in ("srp", "stdout")),
            "examples/inspection_json.modules.json", "examples/modules/integer_series.srp",
        ) if contract_version in EXTERNAL_DOCS_VERSIONS else ()
        type_tooling_files = (
            "examples/interned_types.rs", "examples/text_construction.srp",
            "examples/text_construction.stdout", "examples/diagnostics/type_error.srp",
            "examples/diagnostics/type_error.diagnostic.json",
        ) if contract_version in ("0.0.5-alpha.3", "0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        project_files = ("docs/project-workflow.md", "docs/releases/v0.0.5-alpha.4.md") if contract_version in ("0.0.5-alpha.4", "0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha5_files = (
            "examples/native_scalar_repeat.srp", "examples/native_scalar_repeat.stdout",
            "docs/proposals/0035-native-scalar-c11.md",
            "docs/releases/v0.0.5-alpha.5.md",
        ) if contract_version in ("0.0.5-alpha.5", "0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_files = (
            "docs/releases/v0.0.6-alpha.1.md", "docs/symbol-index.md",
            "docs/root-mean-square.md",
            "examples/symbol_index.rs", "examples/symbol_navigation.srp",
            "examples/symbol_navigation.stdout", "examples/modules/navigation_values.srp",
            "examples/symbol_navigation.symbols.json", "examples/symbol_navigation.references.json",
            "examples/root_mean_square.srp", "examples/root_mean_square.stdout",
        ) if contract_version in ("0.0.6-alpha.1", "0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_2_files = (
            "docs/releases/v0.0.6-alpha.2.md",
            "docs/releases/v0.0.6-alpha.2-publication.md",
            "docs/proposals/0037-compiler-owned-native-ir.md",
            "docs/development/incremental-invalidation.md",
            "docs/development/semantic-cache.md",
            "docs/development/token-cache.md",
            "docs/development/syntax-cache.md",
            "docs/development/cache-eviction.md",
            "docs/development/cache-edit-planning.md",
        ) if contract_version in ("0.0.6-alpha.2", "0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_3_files = (
            "docs/releases/v0.0.6-alpha.3.md",
            "docs/releases/v0.0.6-alpha.3-publication.md",
            "docs/releases/v0.0.6-alpha.3-preparation.md",
            "docs/topk-selection.md",
            "docs/temperature-softmax.md",
            "examples/topk_scores.srp",
            "examples/topk_scores.stdout",
            "examples/temperature_softmax.srp",
            "examples/temperature_softmax.stdout",
        ) if contract_version in ("0.0.6-alpha.3", "0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_4_files = (
            "docs/releases/v0.0.6-alpha.4.md",
            "docs/releases/v0.0.6-alpha.4-publication.md",
            "docs/releases/v0.0.6-alpha.4-preparation.md",
            "docs/native-elf64.md", "docs/cosine-similarity.md",
            "docs/sampled-calculus.md",
            "examples/sampled_calculus.srp", "examples/sampled_calculus.stdout",
            "examples/sample_cumulative_area.srp", "examples/sample_cumulative_area.stdout",
            "examples/cosine_similarity.srp", "examples/cosine_similarity.stdout",
        ) if contract_version in ("0.0.6-alpha.4", "0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_5_files = (
            "docs/releases/v0.0.6-alpha.5.md",
            "docs/releases/v0.0.6-alpha.5-publication.md",
            "docs/releases/v0.0.6-alpha.5-development-plan.md",
            "docs/nucleus-selection.md", "docs/pearson-correlation.md",
            "docs/native-elf64.md",
            "examples/nucleus_selection.srp",
            "examples/nucleus_selection.stdout",
            "examples/pearson_correlation.srp",
            "examples/pearson_correlation.stdout",
        ) if contract_version in ("0.0.6-alpha.5", "0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_6_files = (
            "docs/releases/v0.0.6-alpha.6.md",
            "docs/releases/v0.0.6-alpha.6-publication.md",
            "docs/tuples.md", "docs/program-input.md", "docs/text-foundations.md",
            "examples/tuples.srp", "examples/tuples.stdout",
            "examples/modules/tuple_pairs.srp", "examples/tuple_types.rs",
            "examples/program_input.srp", "examples/program_input.stdin",
            "examples/program_input.stdout", "examples/program_input.rs",
            "examples/text_foundations.srp", "examples/text_foundations.stdout",
            "examples/core_input_tuple.srp", "examples/core_input_tuple.stdin",
            "examples/core_input_tuple.stdout", "examples/modules/input_record.srp",
        ) if contract_version in ("0.0.6-alpha.6", "0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_7_files = (
            "docs/releases/v0.0.6-alpha.7-publication.md",
            "examples/conditional_unicode.srp", "examples/conditional_unicode.stdout",
        ) if contract_version in ("0.0.6-alpha.7", "0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_8_files = (
            "docs/releases/v0.0.6-alpha.8-publication.md",
            "docs/project-v2.md", "docs/project-info.md", "docs/project-testing.md",
            "docs/assertions.md", "examples/assertions.srp", "examples/assertions.stdout",
            "examples/projects/calculator/README.md",
            "examples/projects/calculator/scarp.project",
            "examples/projects/calculator/src/main.srp",
            "examples/projects/calculator/src/math.srp",
            "examples/projects/calculator/tests/addition.srp",
            "examples/projects/calculator/tests/input.srp",
            "examples/projects/calculator/tests/input.stdin",
        ) if contract_version in ("0.0.6-alpha.8", "0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_9_files = (
            "docs/releases/v0.0.6-alpha.9-publication.md", "docs/bigint.md",
            "examples/bigint_arithmetic.srp", "examples/bigint_arithmetic.stdout",
            "examples/bigint_module.srp", "examples/bigint_module.stdout",
            "examples/bigint_sequences.srp", "examples/bigint_sequences.stdout",
            "examples/modules/bigint_math.srp",
        ) if contract_version in ("0.0.6-alpha.9", "0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_10_files = (
            "docs/releases/v0.0.6-alpha.10-publication.md", "docs/fixed-arrays.md",
            "docs/program-input.md", "examples/fixed_arrays.srp", "examples/fixed_arrays.stdout",
            "examples/bigint_exact.srp", "examples/bigint_exact.stdout",
            "examples/interactive/greeting.srp", "examples/interactive/greeting.stdin",
            "examples/interactive/greeting.stdout",
        ) if contract_version in ("0.0.6-alpha.10", "0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_11_files = (
            "docs/releases/v0.0.6-alpha.11-publication.md", "docs/decimal.md",
            "examples/decimal_exact.srp", "examples/decimal_exact.stdout",
            "examples/interactive/exact_decimal.srp", "examples/interactive/exact_decimal.stdin",
            "examples/interactive/exact_decimal.stdout",
        ) if contract_version in ("0.0.6-alpha.11", "0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_12_files = (
            "docs/releases/v0.0.6-alpha.12-publication.md", "docs/task-board.md",
            "docs/typed-dynamic-lists.md", "docs/typed-maps.md",
            "examples/projects/task-board/scarp.project",
            "examples/projects/task-board/src/main.srp",
            "examples/projects/task-board/src/board.srp",
            "examples/projects/task-board/stdout.txt",
            "examples/projects/task-board/tests/lifecycle.srp",
            "examples/projects/task-board/tests/validation.srp",
            "examples/projects/task-board/tests/capacity.srp",
            "examples/map_projections.srp", "examples/map_projections.stdout",
        ) if contract_version in ("0.0.6-alpha.12", "0.0.6-alpha.13") else ()
        alpha6_13_files = (
            "docs/releases/v0.0.6-alpha.13-publication.md", "docs/symbol-index.md",
            "examples/aggregate_resource_boundaries.srp", "examples/aggregate_resource_boundaries.stdout",
            "examples/map_projection_snapshots.srp", "examples/map_projection_snapshots.stdout",
            "examples/syntax_cache_snapshot.srp", "examples/syntax_cache_snapshot.stdout",
            "examples/semantic_cache_snapshot.srp", "examples/semantic_cache_snapshot.stdout",
            "examples/revision_cache_snapshot.srp", "examples/revision_cache_snapshot.stdout",
            "examples/revision_watermark_snapshot.srp", "examples/revision_watermark_snapshot.stdout",
            "examples/revision_ceiling_snapshot.srp", "examples/revision_ceiling_snapshot.stdout",
            "examples/revision_range_snapshot.srp", "examples/revision_range_snapshot.stdout",
        ) if contract_version == "0.0.6-alpha.13" else ()
        alpha6_14_files = (
            "docs/releases/v0.0.6-alpha.14-publication.md",
            "examples/structured_pattern_coverage.srp", "examples/structured_pattern_coverage.stdout",
            "examples/map_string_projection_snapshots.srp", "examples/map_string_projection_snapshots.stdout",
        ) if coverage_version in ("0.0.6-alpha.14", "0.0.6-alpha.15", "0.0.6-alpha.16", "0.0.6-alpha.17", "0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha6_15_files = (
            "docs/releases/v0.0.6-alpha.15-publication.md", "docs/native-elf64.md",
            "docs/development/semantic-cache.md",
        ) if coverage_version in ("0.0.6-alpha.15", "0.0.6-alpha.16", "0.0.6-alpha.17", "0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha6_16_files = (
            "docs/releases/v0.0.6-alpha.16-publication.md", "docs/order-statistics.md",
            "examples/order_statistics.srp", "examples/order_statistics.stdout",
            "docs/scalar-utilities.md", "examples/core_collections.srp",
            "examples/core_collections.stdout", "examples/modules/collection_tools.srp",
        ) if coverage_version in ("0.0.6-alpha.16", "0.0.6-alpha.17", "0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha6_17_files = (
            "docs/releases/v0.0.6-alpha.17-publication.md",
            "docs/fixed-arrays.md", "docs/program-input.md",
            "examples/array_traversal.srp", "examples/array_traversal.stdout",
            "examples/interactive/boolean_prompt.srp", "examples/interactive/boolean_prompt.stdin",
            "examples/interactive/boolean_prompt.stdout",
        ) if coverage_version in ("0.0.6-alpha.17", "0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha6_18_files = (
            "docs/releases/v0.0.6-alpha.18-publication.md",
            "examples/array_updates.srp", "examples/array_updates.stdout",
        ) if coverage_version in ("0.0.6-alpha.18", "0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha6_19_files = (
            "docs/releases/v0.0.6-alpha.19-publication.md",
            "examples/callable_effect_boundaries.srp", "examples/callable_effect_boundaries.stdout",
        ) if coverage_version in ("0.0.6-alpha.19", "0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha6_20_files = (
            "docs/releases/v0.0.6-alpha.20-publication.md",
            "docs/releases/v0.0.6-alpha.20-preparation.md",
            "examples/checked_elf64_function.rs", "examples/checked_elf64_function.srp",
            "examples/checked_elf64_function.stdout",
            "examples/tuple_index_updates.srp", "examples/tuple_index_updates.stdout",
            "examples/tuple_ordering.srp", "examples/tuple_ordering.stdout",
        ) if coverage_version in ("0.0.6-alpha.20", "0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha7_1_files = (
            "docs/releases/v0.0.7-alpha.1-publication.md",
            "docs/releases/v0.0.7-alpha.1-validation.md",
            "examples/array_concat.srp", "examples/array_concat.stdout",
            "examples/integer_reductions.srp", "examples/integer_reductions.stdout",
            "examples/native_bounded_loops.srp", "examples/native_bounded_loops.stdout",
            "examples/native_conditional_function.srp", "examples/native_conditional_function.stdout",
        ) if coverage_version in ("0.0.7-alpha.1", "0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha7_2_files = (
            "docs/releases/v0.0.7-alpha.2-publication.md",
            "docs/releases/v0.0.7-alpha.2-validation.md",
            "docs/native-object-output.md", "docs/native-value-layout.md",
            "examples/native_bounded_entry.srp", "examples/native_bounded_entry.stdout",
            "examples/native_direct_calls.srp", "examples/native_direct_calls.stdout",
            "examples/native_wide_calls.srp", "examples/native_wide_calls.stdout",
        ) if coverage_version in ("0.0.7-alpha.2", "0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha7_3_files = (
            "docs/releases/v0.0.7-alpha.3-publication.md",
            "docs/generic-functions.md", "docs/string-operators.md",
            "examples/native_aggregate_locals.srp", "examples/native_aggregate_locals.stdout",
            "examples/string_operators.srp", "examples/string_operators.stdout",
        ) if coverage_version in ("0.0.7-alpha.3", "0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha7_4_files = (
            "docs/releases/v0.0.7-alpha.4-publication.md",
            "docs/development/bigint-100m-acceptance.md",
            "docs/development/bigint-file-arithmetic.md",
            "examples/bigint_wide_exponents.srp", "examples/bigint_wide_exponents.stdout",
            "examples/native_recursive_entry.srp", "examples/native_recursive_entry.stdout",
            "examples/native_nested_aggregate_locals.srp",
            "examples/native_nested_aggregate_locals.stdout",
        ) if coverage_version in ("0.0.7-alpha.4", "0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha7_5_files = (
            "docs/releases/v0.0.7-alpha.5-publication.md",
            "docs/source-tensors.md", "docs/fixed-width-integers.md", "docs/native-linux-executable.md",
            "examples/tensor_learning.srp", "examples/tensor_learning.stdout",
            "examples/tensor_or_network.srp", "examples/tensor_or_network.stdout",
            "examples/native_linux_exit.srp", "examples/native_linux_exit.stdout",
        ) if coverage_version in ("0.0.7-alpha.5", "0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha7_6_files = ("docs/releases/v0.0.7-alpha.6-publication.md",) if coverage_version in ("0.0.7-alpha.6", "0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha8_1_files = ("docs/releases/v0.0.8-alpha.1-publication.md",) if coverage_version in ("0.0.8-alpha.1", "0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha8_2_files = ("docs/releases/v0.0.8-alpha.2-publication.md",) if coverage_version in ("0.0.8-alpha.2", "0.0.8-alpha.3") else ()
        alpha8_3_files = ("docs/releases/v0.0.8-alpha.3-publication.md",) if coverage_version == "0.0.8-alpha.3" else ()
        alpha8_4_files = (
            "docs/releases/v0.0.8-alpha.4-publication.md", "docs/type-introspection.md",
            "examples/type_introspection.srp", "examples/type_introspection.stdout",
        ) if version in {"0.0.8-alpha.4", "0.0.8-alpha.5", "0.0.8-alpha.6", "0.0.8-alpha.7", "0.0.8-alpha.8", "0.0.8-alpha.9", "0.0.8-alpha.10", "0.0.9-alpha.1", "0.0.9-alpha.2", "0.0.9-alpha.3", "0.0.9-alpha.4", "0.0.9-alpha.5", "0.0.9-alpha.6", "0.0.10-alpha.1"} else ()
        release_files = (METADATA_MEMBER,) if coverage_version in EXTERNAL_DOCS_VERSIONS else (f"docs/releases/v{version}.md",)
        if version in {"0.0.8-alpha.5", "0.0.8-alpha.6", "0.0.8-alpha.7", "0.0.8-alpha.8", "0.0.8-alpha.9", "0.0.8-alpha.10", "0.0.9-alpha.1", "0.0.9-alpha.2", "0.0.9-alpha.3", "0.0.9-alpha.4", "0.0.9-alpha.5", "0.0.9-alpha.6", "0.0.10-alpha.1"}:
            release_files += (f"docs/releases/v{version}-publication.md",)
        if version in {"0.0.8-alpha.8", "0.0.8-alpha.9", "0.0.8-alpha.10", "0.0.9-alpha.1", "0.0.9-alpha.2", "0.0.9-alpha.3", "0.0.9-alpha.4", "0.0.9-alpha.5", "0.0.9-alpha.6", "0.0.10-alpha.1"}:
            release_files += (
                f"docs/releases/v{version}.md", "docs/native-linux-executable.md",
                "examples/native_host_reachable.srp", "examples/native_host_reachable.stdout",
            )
        if version in {"0.0.8-alpha.9", "0.0.8-alpha.10", "0.0.9-alpha.1", "0.0.9-alpha.2", "0.0.9-alpha.3", "0.0.9-alpha.4", "0.0.9-alpha.5", "0.0.9-alpha.6", "0.0.10-alpha.1"}:
            release_files += (
                "examples/diagnostics/type_error.srp",
                "examples/diagnostics/type_error.diagnostic.json",
            )
        for member in (
            executable, "LICENSE", "README.md", "CHANGELOG.md", "CONTRIBUTING.md",
            *release_files, "examples/bindings.srp",
            "examples/mutable.srp", "examples/scopes.srp", "examples/decisions.srp",
            *iteration_examples, *syntax_migration_files, *function_files, *float_files, *vector_files,
            *alpha3_files, *alpha4_files, *module_files, *alpha2_files, *type_tooling_files,
            *project_files, *alpha5_files, *alpha6_files, *alpha6_2_files, *alpha6_3_files, *alpha6_4_files, *alpha6_5_files, *alpha6_6_files,
            *alpha6_7_files, *alpha6_8_files, *alpha6_9_files, *alpha6_10_files, *alpha6_11_files, *alpha6_12_files, *alpha6_13_files, *alpha6_14_files, *alpha6_15_files, *alpha6_16_files, *alpha6_17_files, *alpha6_18_files, *alpha6_19_files, *alpha6_20_files,
            *alpha7_1_files, *alpha7_2_files, *alpha7_3_files, *alpha7_4_files, *alpha7_5_files, *alpha7_6_files, *alpha8_1_files, *alpha8_2_files, *alpha8_3_files, *alpha8_4_files,
        ):
            if root + "/" + member not in paths:
                raise ValueError(f"{name}: missing {member}")
        checksums.append(checksum)
        print(f"Verified {name}: {digest}")
    return "".join(sorted(checksums))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--source-directory", type=Path, help="compare packaged docs/examples with exact Git blobs")
    args = parser.parse_args()
    try:
        manifest = verify(args.directory, args.version, args.commit, args.source_directory)
        path = args.directory / "SHA256SUMS"
        if args.write_manifest:
            with path.open("x", encoding="utf-8", newline="\n") as output:
                output.write(manifest)
        elif path.read_text(encoding="utf-8") != manifest:
            raise ValueError("SHA256SUMS differs from the verified archives")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, tarfile.TarError, zipfile.BadZipFile) as error:
        parser.exit(1, f"release verification failed: {error}\n")


if __name__ == "__main__":
    main()
