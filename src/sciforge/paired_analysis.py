"""Auditable paired evaluation analysis, independent of model-training dependencies."""

import math


def matched_cases(evaluation: dict) -> list[dict]:
    """Require complete, unique same-case pairs before doing paired statistics."""
    cases = evaluation.get("cases")
    if not isinstance(cases, list) or not cases or len(cases) != evaluation["count"]:
        raise ValueError("Complete nonempty case records are required")
    ids = set()
    for case in cases:
        identifier = case["id"]
        if type(identifier) is not int or identifier < 0 or identifier in ids:
            raise ValueError("Case IDs must be unique nonnegative integers")
        ids.add(identifier)
        before, after = case["frozen"], case["candidate"]
        if before["id"] != identifier or after["id"] != identifier:
            raise ValueError("Case ID mismatch")
        reference = before["reference_conductivity"]
        if not math.isfinite(reference) or reference <= 0 or after["reference_conductivity"] != reference:
            raise ValueError("Mismatched or invalid reference conductivity")
    return cases
