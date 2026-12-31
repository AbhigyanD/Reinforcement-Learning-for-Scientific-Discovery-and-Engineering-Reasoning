import pytest

from sciforge.dataset_manifest import dataset_fingerprint
from sciforge.generate import generate


def test_fingerprint_matches_only_identical_content():
    rows = generate(4, 24)
    assert dataset_fingerprint(rows) == dataset_fingerprint(generate(4, 24))
    assert dataset_fingerprint(rows) != dataset_fingerprint(generate(4, 25))
    assert dataset_fingerprint(rows) != dataset_fingerprint(rows[::-1])
    assert dataset_fingerprint(rows) == dataset_fingerprint([
        dict(reversed(list(row.items()))) for row in rows
    ])
    with pytest.raises(ValueError, match="Duplicate"):
        dataset_fingerprint([rows[0], rows[0]])
