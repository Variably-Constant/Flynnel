"""Writes LICENSE-THIRD-PARTY.txt, the license texts of the code from other
projects inside a wheel. Run it before the wheel is built.

license_texts.py <Rust target of the wheel, such as x86_64-pc-windows-msvc>

It fails when a crate has no license text. A crate that ships none gets one
from the list in ../pwrs/Cargo.toml, which the PowerShell module uses too.
"""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAMES = ("license", "licence", "copying", "notice", "unlicense")
RULE = "\n" + "=" * 78 + "\n"


def cargo(command, *arguments):
    """The output of a cargo command about the package beside this script."""
    line = ["cargo", command, "--locked", "--manifest-path", str(HERE / "Cargo.toml"), *arguments]
    return subprocess.run(line, check=True, stdout=subprocess.PIPE).stdout.decode("utf-8")


def linked(target):
    """The crates that are compiled into the library, as `name@version`."""
    tree = cargo("tree", "--target", target, "--edges", "normal,no-proc-macro",
                 "--prefix", "none", "--format", "{p}")
    words = [line.split() for line in tree.splitlines() if line.strip()]
    return sorted({f"{name}@{version.removeprefix('v')}" for name, version, *_rest in words})


def texts(key, package, supplied):
    """The license texts of a package, from its folder or the supplied ones."""
    folder = Path(package["manifest_path"]).parent
    files = [f for f in sorted(folder.iterdir()) if f.is_file() and f.name.lower().startswith(NAMES)]
    named = package["license_file"]
    if named and (folder / named).resolve() not in [f.resolve() for f in files]:
        files.append(folder / named)
    if not files:
        if key not in supplied:
            sys.exit(f"{key} has no license text")
        files = [ROOT / "pwrs" / supplied[key]]
    return [f.read_text(encoding="utf-8", errors="replace").strip() for f in files]


def main():
    metadata = json.loads(cargo("metadata", "--format-version", "1"))
    packages = {f"{p['name']}@{p['version']}": p for p in metadata["packages"]}
    module = tomllib.loads((ROOT / "pwrs" / "Cargo.toml").read_text(encoding="utf-8"))
    supplied = module["package"]["metadata"]["pwrs"]["license-files"]
    others = [key for key in linked(sys.argv[1]) if packages[key]["source"] is not None]
    # Many crates have the same text, which is written once below their names.
    users = {}
    for key in others:
        package = packages[key]
        title = f"{package['name']} {package['version']} ({package['license']}) {package['repository']}"
        for text in texts(key, package, supplied):
            users.setdefault("\n".join(map(str.rstrip, text.splitlines())), []).append(title)
    parts = [(ROOT / "THIRD-PARTY-LICENSES.md").read_text(encoding="utf-8").strip()]
    parts += ["\n".join(titles) + "\n\n" + text for text, titles in users.items()]
    out = HERE / "LICENSE-THIRD-PARTY.txt"
    out.write_text(RULE.join(parts) + "\n", encoding="utf-8")
    print(f"{out.name}: the license texts of {len(others)} crates")


main()
