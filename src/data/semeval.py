"""SemEval-2014 Task 4 restaurants ATSA loader (term-level polarity).

Official source: SemEval-2014 Task 4 via META-SHARE, licence MS-NC-NoReD 2.0
(academic, non-commercial, NO redistribution) — files stay local only, never
committed or shared. The XMLs fetched here are the official
`Restaurants_Train_v2.xml` (Train v2.0) and `Restaurants_Test_Data_Gold.xml`
(Test Data - Gold Annotations), mirrored by
huggingface.co/datasets/alexcadillon/SemEval2014Task4; checksums in
data/raw/semeval/SHA256SUMS.

Unlike MAMS, the label set has four classes: positive / negative / neutral /
conflict (plan.md 3.2), which is why the transfer model is two-stage.
"""

from pathlib import Path

from src.data.atsa import AtsaRow, load_atsa_xml

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw" / "semeval"
SPLIT_FILES = {
    "train": "Restaurants_Train_v2.xml",
    "test": "Restaurants_Test_Data_Gold.xml",
}


def load_semeval2014_restaurants(split: str, data_dir: Path = DATA_DIR) -> list[AtsaRow]:
    """Load a SemEval-2014 restaurants split (train/test) as flat rows."""
    return load_atsa_xml(data_dir / SPLIT_FILES[split])
