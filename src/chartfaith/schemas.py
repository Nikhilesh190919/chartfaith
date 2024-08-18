"""Pydantic models for encounter notes, drafted summaries and the seeded dataset."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from chartfaith.claims import split_sentences
from chartfaith.normalize import Anchors

ERROR_TYPES = ("dose", "laterality", "negation", "date", "unsupported")
LABELS = (*ERROR_TYPES, "paraphrase", "clean")


class NoteSentence(BaseModel):
    id: str
    section: str = ""
    text: str


class AnchorDates(BaseModel):
    admission: date | None = None
    surgery: date | None = None
    discharge: date | None = None


class Notes(BaseModel):
    """The source chart for one encounter: numbered sentences and the dates relative days use."""

    encounter_id: str = "encounter"
    anchors: AnchorDates = Field(default_factory=AnchorDates)
    sentences: list[NoteSentence]

    def to_anchors(self) -> Anchors:
        return Anchors(self.anchors.admission, self.anchors.surgery, self.anchors.discharge)

    @classmethod
    def from_text(cls, text: str, encounter_id: str = "encounter") -> Notes:
        spans = split_sentences(text)
        sentences = [
            NoteSentence(id=f"s{i:02d}", text=text[a:b]) for i, (a, b) in enumerate(spans, start=1)
        ]
        return cls(encounter_id=encounter_id, sentences=sentences)

    @classmethod
    def load(cls, path: str | Path) -> Notes:
        """Read a notes file: either the full JSON schema or {"text": "..."} to be split."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "sentences" not in data and "text" in data:
            return cls.from_text(data["text"], data.get("encounter_id", "encounter"))
        return cls.model_validate(data)


class RefUnit(BaseModel):
    """One atomic claim of the reference summary. `text` has no terminal period."""

    id: str
    kind: str
    text: str


class SummaryUnit(BaseModel):
    id: str
    kind: str
    start: int
    end: int
    text: str
    label: str = "clean"


class Planted(BaseModel):
    """One seeded perturbation: which unit changed, how, and which entity it is about."""

    unit_id: str
    type: str
    detail: str
    original: str
    replacement: str
    entity: str


class Encounter(BaseModel):
    id: str
    split: str  # "dev" (tunes the baseline only) or "test"
    notes: Notes
    sentences: list[list[RefUnit]]  # reference summary: sentences of coordinated units
    plan: list[Planted]
    reference_text: str
    draft_text: str
    draft_units: list[SummaryUnit]


class Dataset(BaseModel):
    seed: int
    encounters: list[Encounter]

    def dump(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.model_dump(mode="json"), indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> Dataset:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def compose_summary(
    sentences: list[list[RefUnit]],
    replacements: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
) -> tuple[str, list[SummaryUnit]]:
    """Join units into a summary text and record each unit's exact character span.

    Units of one sentence are joined with " and "; the sentence's final period belongs to its
    last unit. `replacements` swaps in perturbed unit text; `labels` tags units with their type.
    """
    replacements = replacements or {}
    labels = labels or {}
    parts: list[str] = []
    units: list[SummaryUnit] = []
    pos = 0
    for sentence in sentences:
        for i, unit in enumerate(sentence):
            text = replacements.get(unit.id, unit.text)
            last = i == len(sentence) - 1
            start = pos
            parts.append(text)
            pos += len(text)
            if last:
                parts.append(".")
                pos += 1
            units.append(
                SummaryUnit(
                    id=unit.id,
                    kind=unit.kind,
                    start=start,
                    end=pos,
                    text="".join(parts)[start:pos],
                    label=labels.get(unit.id, "clean"),
                )
            )
            if not last:
                parts.append(" and ")
                pos += 5
        parts.append(" ")
        pos += 1
    return "".join(parts).rstrip(), units
