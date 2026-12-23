"""Fail closed if the Scarp Cargo workspace gains external dependencies."""
import json
from pathlib import Path
import subprocess
import tomllib


def validate(metadata, lock):
    """Check all declared dependencies, including optional/dev/target ones."""
    errors = []
    members = set(metadata["workspace_members"])
    packages = metadata["packages"]
    ids = {p["id"] for p in packages}
    if not members or not members <= ids:
        errors.append("missing workspace package metadata")
    if ids != members:
        errors.append("resolved package outside the workspace")
    allowed = {(p["name"], p["version"]) for p in packages if p["id"] in members}
    workspace_names = {name for name, _ in allowed}
    for p in packages:
        if p.get("source") is not None:
            errors.append(f"external source: {p['name']}")
        for dep in p["dependencies"]:
            if (dep.get("source") is not None or not dep.get("path")
                    or dep["name"] not in workspace_names):
                errors.append(f"{p['name']}: external dependency {dep['name']}")
    locked = lock["package"]
    if {(p["name"], p["version"]) for p in locked} != allowed:
        errors.append("lockfile packages differ from workspace packages")
    for p in locked:
        if "source" in p or "checksum" in p:
            errors.append(f"external lockfile package: {p['name']}")
    return errors


def main():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["cargo", "metadata", "--locked", "--offline", "--all-features",
         "--format-version", "1"], cwd=root, check=True,
        capture_output=True, text=True,
    )
    with (root / "Cargo.lock").open("rb") as handle:
        errors = validate(json.loads(result.stdout), tomllib.load(handle))
    if errors:
        raise SystemExit("Zero Dependencies failed:\n" + "\n".join(errors))
    print("Zero Dependencies: workspace and lockfile contain no external packages")


if __name__ == "__main__":
    main()
