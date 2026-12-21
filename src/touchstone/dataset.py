import json
from pathlib import Path

from pydantic import ValidationError

from touchstone.models import Case


def load_dataset(path: Path) -> list[Case]:
    cases: list[Case] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            try:
                case = Case.model_validate_json(line)
            except (ValidationError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid case: {exc}") from exc
            if case.id in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate case id {case.id!r}")
            seen_ids.add(case.id)
            cases.append(case)
    if not cases:
        raise ValueError(f"{path}: dataset contains no cases")
    return cases
