import hashlib
import math

import pytest
from pydantic import ValidationError

from rag_engine.schemas.chunk import Chunk
from rag_engine.schemas.retrieval import RetrievedChunk

DIGEST = hashlib.sha256(b"chunk").hexdigest()
CHUNK = Chunk(
    chunk_id=DIGEST,
    document_id=DIGEST,
    content="Loan policy.",
    source="policy.md",
    file_type="md",
    chunk_index=0,
    start_char=0,
    end_char=12,
    content_hash=DIGEST,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (-1.1920928955078125e-07, 0.0),
        (-2.384185791015625e-07, 0.0),
        (2.000000238418579, 2.0),
        (0.0, 0.0),
        (1e-7, 1e-7),
        (0.42, 0.42),
        (2.0, 2.0),
    ],
)
def test_distance_absorbs_only_rounding_error(raw: float, expected: float) -> None:
    assert RetrievedChunk(chunk=CHUNK, distance=raw).distance == expected


@pytest.mark.parametrize("raw", [-0.001, -1.0, 2.001, math.nan, math.inf, -math.inf])
def test_distance_rejects_genuinely_invalid_values(raw: float) -> None:
    with pytest.raises(ValidationError):
        RetrievedChunk(chunk=CHUNK, distance=raw)
