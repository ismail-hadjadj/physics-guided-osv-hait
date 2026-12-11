"""Canonical three-stage curriculum with inspectable pair-type filtering."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from osv.datasets.pairs import SignaturePairRecord


DEFAULT_CURRICULUM = {
    "stage_1": {"epochs": [1, 5], "negatives": ["random"]},
    "stage_2": {"epochs": [6, 10], "negatives": ["random", "skilled"]},
    "stage_3": {"epochs": [11, 15], "negatives": ["random", "skilled", "synthetic"]},
}


class CurriculumScheduler:
    def __init__(self, curriculum_config: Dict[str, Any] = None):
        self.config = curriculum_config or DEFAULT_CURRICULUM
        self._validate()

    def _validate(self) -> None:
        previous_end = 0
        for index in (1, 2, 3):
            stage = self.config[f"stage_{index}"]
            start, end = map(int, stage["epochs"])
            if start != previous_end + 1 or end < start:
                raise ValueError("Curriculum stages must be contiguous and ordered")
            if not set(stage["negatives"]).issubset({"random", "skilled", "synthetic"}):
                raise ValueError("Unknown curriculum negative type")
            previous_end = end

    def get_stage(self, epoch: int) -> int:
        for index in (1, 2, 3):
            start, end = self.config[f"stage_{index}"]["epochs"]
            if int(start) <= epoch <= int(end):
                return index
        raise ValueError(f"Epoch {epoch} is outside the configured curriculum")

    def get_allowed_negative_types(self, epoch: int) -> List[str]:
        return list(self.config[f"stage_{self.get_stage(epoch)}"]["negatives"])

    def filter_records(self, records: Sequence[SignaturePairRecord], epoch: int) -> List[SignaturePairRecord]:
        allowed = set(self.get_allowed_negative_types(epoch))
        selected = [record for record in records if record.pair_type == "positive" or record.pair_type in allowed]
        observed = {record.pair_type for record in selected}
        if "positive" not in observed or not allowed.issubset(observed):
            raise ValueError(f"Curriculum stage {self.get_stage(epoch)} lacks required pair types: {allowed - observed}")
        if self.get_stage(epoch) == 3 and "synthetic" in allowed and "synthetic" not in observed:
            raise RuntimeError("Stage 3 must contain selected synthetic hard negatives")
        return selected
