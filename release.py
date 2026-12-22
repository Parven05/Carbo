"""Package the source and bundled datasets for a learning prototype release."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent


def main() -> None:
    destination = ROOT / "release" / "carbon-ml-lab.zip"
    destination.parent.mkdir(exist_ok=True)
    files = [
        ROOT / name
        for name in (
            "main.py", "main.spec", "release.py", "styles.qss", "README.md",
            "requirements.txt", "LICENSE",
        )
    ]
    for pattern in ("scripts/*.py", "train/*.py", "data/*.csv", "data/*.xlsx"):
        files.extend(ROOT.glob(pattern))
    files.append(ROOT / "resources/images/favicon.png")
    executable = ROOT / "dist" / "Carbon ML Lab.exe"
    if executable.is_file():
        files.append(executable)

    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT))
    print(f"Created {destination}")


if __name__ == "__main__":
    main()
