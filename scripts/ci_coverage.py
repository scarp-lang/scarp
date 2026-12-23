"""Run instrumented compiler tests and report project-source LLVM coverage."""
import json
import os
from pathlib import Path
import subprocess
import tempfile


def capture(*args):
    return subprocess.check_output(args, text=True).strip()


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    host = next(line.split(": ", 1)[1] for line in capture("rustc", "-vV").splitlines()
                if line.startswith("host: "))
    tools = Path(capture("rustc", "--print", "sysroot")) / "lib/rustlib" / host / "bin"
    with tempfile.TemporaryDirectory(prefix="scarp-coverage-") as temporary:
        work = Path(temporary)
        env = dict(os.environ, CARGO_TARGET_DIR=str(work / "target"),
                   RUSTFLAGS="-C instrument-coverage", CARGO_INCREMENTAL="0",
                   LLVM_PROFILE_FILE=str(work / "%p-%m.profraw"))
        result = subprocess.run(
            ["cargo", "test", "--locked", "--offline", "--no-run",
             "--message-format=json", "--lib", "--test", "ci_conformance",
             "--test", "ci_frontend_fuzz"], env=env, check=True,
            text=True, stdout=subprocess.PIPE,
        )
        executables = sorted({row["executable"] for row in map(json.loads, result.stdout.splitlines())
                              if row.get("reason") == "compiler-artifact"
                              and row.get("profile", {}).get("test") and row.get("executable")})
        if len(executables) < 3:
            raise RuntimeError("expected library and both integration test executables")
        for executable in executables:
            subprocess.run([executable], env=env, check=True)
        profiles = sorted(work.glob("*.profraw"))
        if not profiles:
            raise RuntimeError("tests produced no coverage profiles")
        merged = work / "coverage.profdata"
        subprocess.run([str(tools / "llvm-profdata"), "merge", "-sparse",
                        *map(str, profiles), "-o", str(merged)], check=True)
        args = [str(tools / "llvm-cov"), "export", "--summary-only",
                f"-instr-profile={merged}", executables[0]]
        for executable in executables[1:]:
            args += ["-object", executable]
        data = json.loads(subprocess.check_output(args, text=True))
        files = {}
        for block in data["data"]:
            for file in block["files"]:
                filename = Path(file["filename"]).resolve()
                if filename.is_relative_to(root / "src"):
                    files[str(filename.relative_to(root))] = file["summary"]
        if not files:
            raise RuntimeError("no coverage mapped to compiler sources")
        lines = sum(item["lines"]["count"] for item in files.values())
        covered = sum(item["lines"]["covered"] for item in files.values())
        if not 0 < covered <= lines:
            raise RuntimeError("invalid or empty source line coverage")
        out = root / "target/ci-coverage"
        out.mkdir(parents=True, exist_ok=True)
        summary = {"scope": "library + conformance + frontend fuzz tests",
                   "line_count": lines, "covered_lines": covered,
                   "line_percent": 100 * covered / lines, "files": files}
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Measured compiler-source line coverage: {covered}/{lines} ({100*covered/lines:.2f}%)")
        print("Measurement only; a coverage threshold requires a reviewed baseline.")


if __name__ == "__main__":
    main()
