"""Prepare a static SonarCloud scan without executing code from the fork."""

import io
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

MAX_COVERAGE_BYTES = 10 * 1024 * 1024
COVERAGE_PROPERTY = "sonar.python.coverage.reportPaths"
CI_FILES = (
    ".github/workflows/ci.yml",
    ".github/workflows/commitlint.yml",
    ".github/workflows/lint-packages.yml",
    ".github/workflows/test-packages.yml",
    ".github/scripts/detect_changed_packages.py",
)


def github_api(endpoint: str, *args: str) -> bytes:
    return subprocess.check_output(["gh", "api", endpoint, *args])


def resolve_pr(repository: str, run: dict) -> None:
    workflow = json.loads(github_api(f"repos/{repository}/actions/workflows/ci.yml"))
    if run["workflow_id"] != workflow["id"]:
        raise ValueError("The completed run did not use the repository CI workflow.")

    head_repo = run["head_repository"]
    owner = head_repo["owner"]["login"]
    pages = json.loads(
        github_api(
            f"repos/{repository}/pulls",
            "--method",
            "GET",
            "--paginate",
            "--slurp",
            "-f",
            "state=open",
            "-f",
            "base=main",
            "-f",
            f"head={owner}:{run['head_branch']}",
        )
    )
    numbers = [
        pr["number"]
        for page in pages
        for pr in page
        if pr["head"]["repo"]
        and pr["head"]["repo"]["id"] == head_repo["id"]
        and pr["head"]["sha"] == run["head_sha"]
    ]
    if not numbers:
        print("No open PR into main matches the completed run and commit.")
        return
    (number,) = numbers
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"number={int(number)}", file=output)


def git(source: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(source), *args])


def fetch_history(source: Path, repository: str, number: int, head_sha: str) -> None:
    source.mkdir()
    git(source, "init", "--quiet")
    git(source, "remote", "add", "origin", f"https://github.com/{repository}.git")
    pr_ref = f"refs/pull/{number}/head"
    git(
        source,
        "fetch",
        "--quiet",
        "--no-tags",
        "--no-recurse-submodules",
        "origin",
        "refs/heads/main:refs/remotes/origin/main",
        f"{pr_ref}:refs/remotes/origin/pr-head",
    )
    if (
        git(source, "rev-parse", "refs/remotes/origin/pr-head").decode().strip()
        != head_sha
    ):
        raise ValueError("The PR changed after the CI run completed.")


def export_source(source: Path, head_sha: str, scan_paths: list[str]) -> None:
    # Preserve Git history and the index for Sonar blame without checking out
    # the PR tree or applying its Git attributes, filters, or submodules.
    git(source, "update-ref", "--no-deref", "HEAD", head_sha)
    git(source, "read-tree", head_sha)
    git(source, "config", "core.filemode", "false")
    entries = git(source, "ls-tree", "-r", "-z", head_sha, "--", *scan_paths)
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, _, object_id = metadata.split()
        if mode not in (b"100644", b"100755"):
            raise ValueError("Sonar scan paths must contain only regular files.")

        relative_path = Path(os.fsdecode(raw_path))
        if relative_path.is_absolute() or {".git", ".."}.intersection(
            relative_path.parts
        ):
            raise ValueError("Sonar scan files must stay within the source directory.")
        file_path = source / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("xb") as file:
            subprocess.run(
                ["git", "-C", str(source), "cat-file", "blob", object_id.decode()],
                stdout=file,
                check=True,
            )


def normalize_coverage(archive: bytes, report_path: Path) -> bytes:
    with zipfile.ZipFile(io.BytesIO(archive)) as coverage:
        (member,) = coverage.infolist()
        if member.filename != "coverage.xml" or member.file_size > MAX_COVERAGE_BYTES:
            raise ValueError(
                f"Unexpected coverage archive for {report_path.parent.name}"
            )
        xml = coverage.read(member).decode("utf-8")

    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError("Coverage XML must not declare a DTD or entities.")

    root = ET.fromstring(xml)
    if root.tag != "coverage":
        raise ValueError("Expected a Cobertura coverage report.")

    package = report_path.parent.name
    local_source = f"src/{package.replace('-', '_')}"
    sources = root.findall("./sources/source")
    if len(sources) != 1 or sources[0].text != local_source:
        raise ValueError(f"Unexpected coverage source for {package}")
    sources[0].text = str(report_path.parent / local_source)

    for entry in root.iter("class"):
        filename = Path(entry.attrib["filename"])
        if filename.is_absolute() or ".." in filename.parts or "\\" in str(filename):
            raise ValueError("Coverage paths must stay within the package source.")

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def prepare_scan(repository: str, run: dict, number: int) -> None:
    source = Path("source")
    pr = json.loads(github_api(f"repos/{repository}/pulls/{number}"))
    head_sha = run["head_sha"]
    if (
        pr["state"] != "open"
        or pr["base"]["ref"] != "main"
        or pr["head"]["sha"] != head_sha
    ):
        raise ValueError("The PR changed after the CI run completed.")

    fetch_history(source, repository, number, head_sha)

    comparison = f"{pr['base']['sha']}...{head_sha}"
    # CI definitions must match the base. Tests and their reports are still fork data.
    if git(source, "diff", "--name-only", "--no-renames", comparison, "--", *CI_FILES):
        raise ValueError("Fork PRs that change the CI definition need a same-repo run.")

    changed_paths = git(
        source,
        "diff",
        "--name-only",
        "--no-renames",
        "-z",
        comparison,
        "--",
        "packages/",
    ).split(b"\0")
    changed_packages = {path.split(b"/")[1] for path in changed_paths if path}

    config = Path("trusted/sonar-project.properties").read_text(encoding="utf-8")
    scan_paths = [
        path
        for line in config.splitlines()
        if line.startswith(("sonar.sources=", "sonar.tests="))
        for path in line.partition("=")[2].split(",")
    ]
    export_source(source, head_sha, scan_paths)
    (coverage_paths,) = (
        line.removeprefix(f"{COVERAGE_PROPERTY}=")
        for line in config.splitlines()
        if line.startswith(f"{COVERAGE_PROPERTY}=")
    )
    reports = [
        report
        for report in map(Path, coverage_paths.split(","))
        if report.parent.name.encode() in changed_packages
    ]
    if reports:
        pages = json.loads(
            github_api(
                f"repos/{repository}/actions/runs/{run['id']}/artifacts?per_page=100",
                "--paginate",
                "--slurp",
            )
        )
        artifacts = {
            artifact["name"]: artifact
            for page in pages
            for artifact in page["artifacts"]
            if not artifact["expired"]
        }
        for report in reports:
            name = f"coverage-xml-{report.parent.name}"
            artifact = artifacts.get(name)
            if not artifact or artifact["size_in_bytes"] > MAX_COVERAGE_BYTES:
                raise ValueError(f"Missing or oversized coverage artifact: {name}")
            archive = github_api(
                f"repos/{repository}/actions/artifacts/{artifact['id']}/zip",
                "--allow-escape-sequences",
            )
            # The destination comes from the trusted config, never from the archive.
            (source / report).write_bytes(normalize_coverage(archive, report))

    with (source / "sonar-project.properties").open("x", encoding="utf-8") as settings:
        for line in config.splitlines():
            if not line.startswith(f"{COVERAGE_PROPERTY}="):
                print(line, file=settings)
        if reports:
            report_paths = ",".join(report.as_posix() for report in reports)
            print(f"{COVERAGE_PROPERTY}={report_paths}", file=settings)
        print(f"sonar.pullrequest.key={number}", file=settings)
        print(f"sonar.pullrequest.branch={pr['head']['ref']}", file=settings)
        print(f"sonar.pullrequest.base={pr['base']['ref']}", file=settings)
        print(f"sonar.scm.revision={head_sha}", file=settings)


if __name__ == "__main__":
    repository = os.environ["GITHUB_REPOSITORY"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    run = event["workflow_run"]
    if sys.argv[1] == "resolve":
        resolve_pr(repository, run)
    elif sys.argv[1] == "prepare":
        prepare_scan(repository, run, int(os.environ["PR_NUMBER"]))
    else:
        sys.exit("Expected resolve or prepare.")
