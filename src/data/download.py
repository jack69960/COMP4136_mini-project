"""Re-fetch the raw datasets, pinned and checksum-verified (replicability).

Fresh clone, one command:

    uv run python -m src.data.download            # fetch missing/corrupt files
    uv run python -m src.data.download --check    # verify local files, no network

Files land in data/raw/<dataset>/ exactly where the loaders expect them.
Every download is byte-verified against the committed
data/raw/<dataset>/SHA256SUMS pins before it is moved into place, so a
different upstream revision cannot silently change the experiments. URLs are
pinned to immutable revisions (commit SHAs at pin time), not branch tips.

Licences: MAMS = Apache-2.0 (redistributable); TweetEval = MIT repo licence;
SemEval-2014 Task 4 = MS-NC-NoReD (academic, non-commercial, NO
redistribution) — fetched locally for this coursework only and never
committed.
"""

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATASETS = ("mams", "tweeteval", "semeval")

LICENCES = {
    "mams": "Apache-2.0 (redistributable; see data/raw/mams/LICENSE)",
    "tweeteval": "MIT repo licence (github.com/cardiffnlp/tweeteval)",
    "semeval": "MS-NC-NoReD: academic, non-commercial, NO redistribution — local coursework use only",
}

_GH = "https://raw.githubusercontent.com"
_MAMS_SHA = "cddcdb0f423b3fdb2c76b70744737abed3a00d17"
_TE_SHA = "4fbd22cd78421f05b1ecdb4fc5725bc7a7bd8f66"
_SEMA_SHA = "3fd43769112ef6517c263e303fbb7dc3002c35df"

# SemEval byte-identical mirror of the official META-SHARE files, at a pinned revision.
_SEMA_HF = f"https://huggingface.co/datasets/alexcadillon/SemEval2014Task4/resolve/{_SEMA_SHA}"

SOURCES: dict[str, dict[str, str]] = {
    "mams": {
        name: f"{_GH}/siat-nlp/MAMS-for-ABSA/{_MAMS_SHA}/data/MAMS-ATSA/raw/{name}"
        for name in ("train.xml", "val.xml", "test.xml")
    },
    "tweeteval": {
        name: f"{_GH}/cardiffnlp/tweeteval/{_TE_SHA}/datasets/sentiment/{name}"
        for name in (
            "train_text.txt",
            "train_labels.txt",
            "val_text.txt",
            "val_labels.txt",
            "test_text.txt",
            "test_labels.txt",
            "mapping.txt",
        )
    },
    "semeval": {
        "Restaurants_Train_v2.xml": (
            f"{_SEMA_HF}/SemEval%2714-ABSA-TrainData_v2%20%26%20AnnotationGuidelines/Restaurants_Train_v2.xml"
        ),
        "Restaurants_Test_Data_Gold.xml": f"{_SEMA_HF}/ABSA_Gold_TestData/Restaurants_Test_Gold.xml",
    },
}


class HashMismatch(RuntimeError):
    """Downloaded bytes do not match the pinned SHA-256."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_pins(dataset: str, root: Path = REPO_ROOT) -> dict[str, str]:
    """Parse data/raw/<dataset>/SHA256SUMS into filename -> sha256.

    Handles both formats present in the repo: repo-relative paths and bare
    filenames. All pinned files are flat inside their dataset directory.
    """
    pins: dict[str, str] = {}
    sums = root / "data" / "raw" / dataset / "SHA256SUMS"
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        digest, _, recorded = line.partition("  ")
        pins[Path(recorded.lstrip("*")).name] = digest.strip()
    return pins


def check(dataset: str, root: Path = REPO_ROOT) -> list[str]:
    """One line per pinned file: 'OK <name>' or 'FAIL <name>: <reason>'. No writes."""
    lines = []
    for name, pin in read_pins(dataset, root).items():
        dest = root / "data" / "raw" / dataset / name
        if not dest.exists():
            lines.append(f"FAIL {name}: missing")
        elif (actual := sha256_file(dest)) != pin:
            lines.append(f"FAIL {name}: sha256 mismatch (expected {pin}, got {actual})")
        else:
            lines.append(f"OK {name}")
    return lines


def fetch(url: str, dest: Path, expected: str) -> None:
    """Download url to dest, verifying sha256 before the file appears."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "COMP4136-data-fetch"})
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
        shutil.copyfileobj(response, out)
    actual = sha256_file(part)
    if actual != expected:
        part.unlink()
        raise HashMismatch(f"{dest.name}: expected sha256 {expected}, got {actual} from {url}")
    part.replace(dest)


def ensure(dataset: str, root: Path = REPO_ROOT) -> None:
    """Fetch every pinned file that is missing or corrupt; skip verified ones."""
    for name, pin in read_pins(dataset, root).items():
        dest = root / "data" / "raw" / dataset / name
        url = SOURCES[dataset][name]
        if dest.exists() and sha256_file(dest) == pin:
            print(f"OK  {dataset}/{name} (already present)")
            continue
        print(f"GET {dataset}/{name} <- {url}")
        fetch(url, dest, pin)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch the pinned raw datasets and verify checksums.")
    parser.add_argument(
        "--dataset",
        action="append",
        choices=list(DATASETS),
        default=[],
        help="fetch only these datasets (default: all)",
    )
    parser.add_argument("--check", action="store_true", help="verify local files against the pins; no network")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root the data/raw tree lives under")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    failures = 0
    for dataset in args.dataset or list(DATASETS):
        print(f"-- {dataset}: {LICENCES[dataset]}")
        try:
            if args.check:
                for line in check(dataset, args.root):
                    print(f"   {line}")
                    failures += 1 if line.startswith("FAIL") else 0
            else:
                ensure(dataset, args.root)
        except (HashMismatch, OSError) as exc:
            print(f"   FAIL {dataset}: {exc}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
