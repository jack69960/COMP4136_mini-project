"""download.py tests: pinned re-fetch of the raw datasets (replicability)."""

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.data import download
from src.data.download import HashMismatch


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_tree(root: Path, dataset: str, pins: dict[str, str]) -> None:
    d = root / "data" / "raw" / dataset
    d.mkdir(parents=True, exist_ok=True)
    (d / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name, digest in pins.items()))


class TestManifest(unittest.TestCase):
    def test_sources_cover_exactly_the_pinned_files(self):
        # given the committed SHA256SUMS pins (tracked, so present in any clone)
        # when compared with the URL manifest
        # then every pinned file has exactly one URL and vice versa (drift guard)
        for dataset in download.DATASETS:
            pins = download.read_pins(dataset, download.REPO_ROOT)
            self.assertTrue(pins, f"no pins for {dataset}")
            self.assertEqual(sorted(pins), sorted(download.SOURCES[dataset]))

    def test_urls_are_https_and_revision_pinned(self):
        # given the manifest
        # when each URL is checked
        # then it is https and carries a commit/dataset revision hash,
        # never a mutable branch tip
        for sources in download.SOURCES.values():
            for url in sources.values():
                self.assertTrue(url.startswith("https://"), url)
                self.assertRegex(url, r"/[0-9a-f]{7,40}/")

    def test_every_dataset_has_a_licence_note(self):
        # given the manifest
        # when licences are looked up
        # then each dataset is covered and SemEval carries the no-redistribution warning
        self.assertEqual(sorted(download.LICENCES), sorted(download.DATASETS))
        self.assertIn("NO redistribution", download.LICENCES["semeval"])


class TestReadPins(unittest.TestCase):
    def test_parses_repo_relative_and_bare_name_formats(self):
        # given SHA256SUMS lines in both formats seen in the repo
        # when parsed
        # then both collapse to flat filename -> digest
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root, "mams", {})
            (root / "data/raw/mams/SHA256SUMS").write_text(
                f"{'a' * 64}  data/raw/mams/train.xml\n{'b' * 64}  val.xml\n"
            )
            self.assertEqual(
                download.read_pins("mams", root),
                {"train.xml": "a" * 64, "val.xml": "b" * 64},
            )


class TestCheck(unittest.TestCase):
    def test_ok_missing_and_mismatch_lines(self):
        # given a tree where one pinned file is good, one corrupt, one absent
        # when checked
        # then each line is 'OK <name>' or 'FAIL <name>: <reason>' and no bytes are touched
        good, corrupt = b"good xml", b"corrupt xml"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root, "mams", {"train.xml": _sha(good), "val.xml": _sha(b"compares"), "test.xml": _sha(b"absent")})
            (root / "data/raw/mams/train.xml").write_bytes(good)
            (root / "data/raw/mams/val.xml").write_bytes(corrupt)
            lines = download.check("mams", root)
            self.assertEqual((root / "data/raw/mams/val.xml").read_bytes(), corrupt)
        by_name = {line.split(" ", 1)[1].rstrip(":").split(":")[0]: line for line in lines}
        self.assertEqual(by_name["train.xml"], "OK train.xml")
        self.assertTrue(by_name["val.xml"].startswith("FAIL val.xml: sha256 mismatch"))
        self.assertEqual(by_name["test.xml"], "FAIL test.xml: missing")


class TestEnsure(unittest.TestCase):
    def _source(self, tmp: str, data: bytes) -> str:
        src = Path(tmp) / "source.bin"
        src.write_bytes(data)
        return src.as_uri()

    def test_fetches_missing_file_and_verifies(self):
        # given a pinned file that is absent locally and a matching source
        # when ensure runs
        # then the exact pinned bytes land and check reports OK
        body = b"<xml>ok</xml>"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root, "mams", {"train.xml": _sha(body)})
            with patch.dict(download.SOURCES, {"mams": {"train.xml": self._source(tmp, body)}}):
                download.ensure("mams", root)
            self.assertEqual((root / "data/raw/mams/train.xml").read_bytes(), body)
            self.assertEqual(download.check("mams", root), ["OK train.xml"])

    def test_replaces_corrupt_local_file(self):
        # given a corrupt local file and a matching source
        # when ensure runs
        # then the file is replaced and no .part remains
        body = b"<xml>fresh</xml>"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root, "mams", {"train.xml": _sha(body)})
            (root / "data/raw/mams/train.xml").write_bytes(b"junk")
            with patch.dict(download.SOURCES, {"mams": {"train.xml": self._source(tmp, body)}}):
                download.ensure("mams", root)
            self.assertEqual((root / "data/raw/mams/train.xml").read_bytes(), body)
            self.assertFalse((root / "data/raw/mams/train.xml.part").exists())

    def test_hash_mismatch_fails_loudly_and_creates_nothing(self):
        # given a source whose bytes contradict the pin
        # when ensure runs
        # then HashMismatch names the file and destination/.part are not left behind
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root, "mams", {"train.xml": _sha(b"expected")})
            with (
                patch.dict(download.SOURCES, {"mams": {"train.xml": self._source(tmp, b"tampered")}}),
                self.assertRaises(HashMismatch) as ctx,
            ):
                download.ensure("mams", root)
            self.assertIn("train.xml", str(ctx.exception))
            self.assertFalse((root / "data/raw/mams/train.xml").exists())
            self.assertFalse((root / "data/raw/mams/train.xml.part").exists())


class TestParseArgs(unittest.TestCase):
    def test_defaults_to_all_datasets_and_no_check(self):
        args = download.parse_args([])
        self.assertEqual(args.dataset, [])
        self.assertFalse(args.check)

    def test_dataset_flag_is_repeatable(self):
        args = download.parse_args(["--dataset", "mams", "--dataset", "semeval", "--check"])
        self.assertEqual(args.dataset, ["mams", "semeval"])
        self.assertTrue(args.check)

    def test_unknown_dataset_rejected(self):
        with self.assertRaises(SystemExit):
            download.parse_args(["--dataset", "nope"])


class TestMain(unittest.TestCase):
    def test_check_mode_exit_codes(self):
        # given a tree missing its pinned file
        # when main runs --check
        # then it exits 1; after the right bytes appear it exits 0
        body = b"x"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_tree(root, "mams", {"train.xml": _sha(body)})
            self.assertEqual(download.main(["--check", "--dataset", "mams", "--root", tmp]), 1)
            (root / "data/raw/mams/train.xml").write_bytes(body)
            self.assertEqual(download.main(["--check", "--dataset", "mams", "--root", tmp]), 0)


if __name__ == "__main__":
    unittest.main()
