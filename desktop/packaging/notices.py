"""Collect dependency notices for a target-specific desktop or gateway build."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def notices(stage, target, local, gateway=False):
    args = ["cargo", "metadata", "--locked", "--offline", "--format-version=1",
            "--filter-platform", target]
    root_name = "rt-gateway" if gateway else "realtime-desktop"
    if gateway:
        args += ["--features", "rt-gateway/cuda"]
    elif local:
        args += ["--features", "realtime-desktop/local-asr"]
    metadata = json.loads(subprocess.check_output(args))
    packages = {p["id"]: p for p in metadata["packages"]}
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    root = next(p for p in packages.values() if p["name"] == root_name)
    pending, seen = [root["id"]], set()
    while pending:
        item = pending.pop()
        if item in seen:
            continue
        seen.add(item)
        for edge in nodes[item]["deps"]:
            if any(entry["kind"] is None for entry in edge["dep_kinds"]):
                pending.append(edge["pkg"])

    rows = []
    for key in sorted(seen):
        pkg = packages[key]
        if not pkg["source"]:
            continue
        name = pkg["name"] + "-" + pkg["version"]
        src = Path(pkg["manifest_path"]).parent
        copied = []
        for path in sorted(src.rglob("*")):
            if not path.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")):
                continue
            if path.is_symlink() or not path.is_file() or path.suffix in (".rs", ".py", ".sh"):
                continue
            rel = Path("notices") / name / path.relative_to(src)
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, stage / rel)
            copied.append(str(rel))
        rows.append({"crate": name, "license": pkg["license"], "repository": pkg["repository"],
                     "files": copied})
    (stage / "third-party.json").write_text(json.dumps(rows, indent=2) + "\n")
    missing = [r["crate"] for r in rows if not r["files"]]
    print("Third-party dependency inventory", len(rows), "without notice files", missing)
    return root["version"]


if __name__ == "__main__":
    notices(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[3] == "gateway")
