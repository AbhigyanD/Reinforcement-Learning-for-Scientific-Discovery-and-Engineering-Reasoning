"""Stable content fingerprints for ordered scientific task splits."""

import hashlib
import json


def dataset_fingerprint(rows: list[dict]) -> str:
    """Hash ordered, complete task records with canonical JSON key ordering."""
    if not rows:
        raise ValueError("Cannot fingerprint an empty split")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(rows):
        raise ValueError("Duplicate dataset IDs")
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
