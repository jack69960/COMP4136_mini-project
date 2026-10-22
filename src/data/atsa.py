"""Shared parser for ATSA-style XML: sentence/text/aspectTerms/aspectTerm.

Both MAMS ATSA and SemEval-2014 Task 4 restaurants use this shape; the
difference is only the label set (MAMS has no conflict class).
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple


class AtsaRow(NamedTuple):
    sentence_id: int  # position of the sentence within the file
    text: str
    term: str
    polarity: str
    from_offset: int
    to_offset: int


def load_atsa_xml(path: Path) -> list[AtsaRow]:
    """Parse an ATSA XML file into flat rows, one per aspect term."""
    root = ET.parse(path).getroot()
    rows = []
    for sentence_id, sentence in enumerate(root.iter("sentence")):
        text = sentence.findtext("text")
        if text is None:
            raise ValueError(f"formatted XML: sentence {sentence_id} has no <text> element")
        for term in sentence.iter("aspectTerm"):
            attrib = term.attrib
            rows.append(
                AtsaRow(
                    sentence_id=sentence_id,
                    text=text,
                    term=attrib["term"],
                    polarity=attrib["polarity"],
                    from_offset=int(attrib["from"]),
                    to_offset=int(attrib["to"]),
                )
            )
    return rows
