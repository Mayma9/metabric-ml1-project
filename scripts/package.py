"""Build the zip of a release: the committed code, the data and the final model.

    python scripts/package.py        # writes metabric-ml1-project-v<version>.zip

Git does not contain the data, and lakeFS runs on one computer only. With this zip, anyone can run the
notebook and the interface.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import __version__  # noqa: E402
from src.config import load_config  # noqa: E402


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def main() -> None:
    if git("status", "--porcelain").strip():
        sys.exit("Some changes are not committed: the zip would not match the release. Commit them first.")
    cfg = load_config()
    model = f"{cfg['paths']['models_dir']}/{cfg['selection']['model_file']}"
    extra = [cfg["paths"]["raw_data"], cfg["paths"]["processed_data"], model]
    missing = [name for name in extra if not (ROOT / name).exists()]
    if missing:
        sys.exit(f"Missing: {', '.join(missing)}. Run `dvc pull` or `dvc repro`.")

    folder = f"metabric-ml1-project-v{__version__}"
    # git archive takes the committed files only, so no key, cache or environment can enter the zip;
    # the last --prefix is the one of the committed files, each other one applies to the file after it
    options = [option for name in extra
               for option in (f"--prefix={folder}/{Path(name).parent.as_posix()}/", f"--add-file={name}")]
    git("archive", "--format=zip", f"--output={folder}.zip", *options, f"--prefix={folder}/", "HEAD")
    print(f"Written: {folder}.zip ({(ROOT / f'{folder}.zip').stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
