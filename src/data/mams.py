"""MAMS ATSA loader (sentence + aspect-term pairs, one row per aspect term).

Source: siat-nlp/MAMS-for-ABSA, Apache-2.0, data/MAMS-ATSA/raw/{train,val,test}.xml.
Raw XML is committed to that repository; checksums in data/raw/mams/SHA256SUMS.
MAMS has three polarities only: positive / neutral / negative (no conflict).
"""

from pathlib import Path

from src.data.atsa import AtsaRow, load_atsa_xml

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "mams"


def load_mams_atsa(split: str, data_dir: Path = DATA_DIR) -> list[AtsaRow]:
    """Load the MAMS ATSA `split` (train/val/test) as flat rows, one per aspect term."""
    return load_atsa_xml(data_dir / f"{split}.xml")
