from __future__ import annotations

import pytest

from chartfaith.evaluate import Evaluation, evaluate
from chartfaith.schemas import Dataset
from chartfaith.synth import build_dataset


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return build_dataset(7)


@pytest.fixture(scope="session")
def evaluation(dataset: Dataset) -> Evaluation:
    return evaluate(dataset)
