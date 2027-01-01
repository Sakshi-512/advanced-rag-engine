"""Exercise ingestion, storage, and retrieval together, without real models."""

import hashlib
import importlib.util
import re
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import ModuleType

import pytest
from pypdf import PdfWriter

from rag_engine.chunking.character import CharacterChunker
from rag_engine.core.config import Settings
from rag_engine.retrieval.bm25 import BM25Retriever
from rag_engine.retrieval.hybrid import HybridRetriever
from rag_engine.vectorstore.store import VectorStore

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ingest_documents.py"
COLLECTION = "lifecycle_test"
DIMENSIONS = {"model-a": 64, "model-b": 64, "model-c": 32}


class FakeEmbeddingService:
    """Embed text as hashed word counts, placing words differently for each model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.fail = False

    def embed_query(self, query: str) -> list[float]:
        if self.fail:
            raise RuntimeError("embedding failed")

        size = DIMENSIONS[self.model_name]
        vector = [0.0] * size

        for word in re.findall(r"\w+", query.lower()):
            digest = hashlib.sha256(f"{self.model_name}:{word}".encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % size] += 1.0

        length = sum(value * value for value in vector) ** 0.5
        return [value / length for value in vector]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


class Workspace:
    """A temporary project with documents, an index, and the real ingestion script."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.documents = root / "documents"
        self.documents.mkdir()
        self.index = root / "chroma"
        self.monkeypatch = monkeypatch
        self.script = self._load_script()
        self.use_model("model-a")

    @staticmethod
    def _load_script() -> ModuleType:
        spec = importlib.util.spec_from_file_location("ingest_documents", SCRIPT)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def use_model(self, model_name: str) -> None:
        settings = Settings(
            _env_file=None,
            chroma_persist_directory=self.index,
            chroma_collection_name=COLLECTION,
            embedding_model_name=model_name,
        )
        store_module = "rag_engine.vectorstore.store"
        self.monkeypatch.setattr(f"{store_module}.get_settings", lambda: settings)
        self.monkeypatch.setattr(
            f"{store_module}.EmbeddingService", lambda: FakeEmbeddingService(model_name)
        )
        self.monkeypatch.setattr(self.script, "get_settings", lambda: settings)
        self.monkeypatch.setattr(self.script, "TokenChunker", lambda model_name: CharacterChunker())

    def write(self, name: str, content: str | bytes) -> None:
        data = content.encode() if isinstance(content, str) else content
        (self.documents / name).write_bytes(data)

    def ingest(self, *arguments: str) -> int:
        """Run ingestion and return its exit status."""
        self.monkeypatch.setattr(
            sys, "argv", ["ingest_documents.py", "--input", str(self.documents), *arguments]
        )

        try:
            self.script.main()
        except SystemExit as exc:
            return int(exc.code or 0)

        return 0


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    return Workspace(tmp_path, monkeypatch)


def open_retriever() -> HybridRetriever:
    """Start a retriever the way the API does."""
    retriever = HybridRetriever(VectorStore(), BM25Retriever())
    retriever.refresh_index()
    return retriever


def sources(results: list) -> set[str]:
    return {result.chunk.source for result in results}


def blank_pdf(path: Path) -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(path)
    return path.read_bytes()


# Resilient ingestion


def test_bad_files_do_not_block_valid_ones(
    workspace: Workspace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_files: dict[str, str | bytes] = {
        "a_blank.md": "  \n",
        "b_empty.txt": "",
        "c_latin1.txt": "café".encode("latin-1"),
        "d_corrupt.pdf": b"not a pdf",
        "e_scanned.pdf": blank_pdf(tmp_path / "blank.pdf"),
        "f_nulls.txt": "\x00\x00",
    }
    for name, content in bad_files.items():
        workspace.write(name, content)
    workspace.write("z_valid.md", "Collateral rules for loans.")

    assert workspace.ingest() == 1

    store = VectorStore()
    assert store.get_all_sources() == {"z_valid.md"}
    assert all(store.get_source_hash(name) is None for name in bad_files)

    captured = capsys.readouterr()
    assert all(name in captured.err for name in bad_files)
    assert "Files failed: 6" in captured.out


def test_failed_file_is_retried_once_fixed(workspace: Workspace) -> None:
    workspace.write("policy.md", " ")
    assert workspace.ingest() == 1

    workspace.write("policy.md", "Collateral rules.")
    assert workspace.ingest() == 0
    assert VectorStore().get_all_sources() == {"policy.md"}


def test_failed_update_keeps_the_previous_version(
    workspace: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace.write("policy.md", "Collateral rules.")
    workspace.ingest()
    original_hash = VectorStore().get_source_hash("policy.md")

    workspace.write("policy.md", b"\xff\xfe\xfa")
    assert workspace.ingest("--sync") == 1

    store = VectorStore()
    assert [chunk.content for chunk in store.get_all_chunks()] == ["Collateral rules."]
    assert store.get_source_hash("policy.md") == original_hash
    assert "previous version still indexed" in capsys.readouterr().err


def test_index_errors_still_stop_ingestion(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace.write("policy.md", "Collateral rules.")

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(VectorStore, "get_source_hash", fail)

    with pytest.raises(RuntimeError, match="database unavailable"):
        workspace.ingest()


# Embedding model changes


@pytest.mark.parametrize("new_model", ["model-b", "model-c"])
def test_changing_the_model_rebuilds_every_embedding(workspace: Workspace, new_model: str) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.write("fees.md", "Late payment fees.")
    workspace.ingest()

    workspace.use_model(new_model)
    assert workspace.ingest() == 0

    store = VectorStore()
    # Identical text has distance 0 only when both sides use the same model.
    for text in ("Minimum applicant age.", "Late payment fees."):
        assert store.search(text)[0].distance == pytest.approx(0, abs=1e-5)
    assert store.get_source_hash("age.md") is not None
    assert store.needs_embedding_rebuild() is False


def test_unchanged_model_does_not_rebuild(
    workspace: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    capsys.readouterr()

    assert workspace.ingest() == 0
    output = capsys.readouterr().out
    assert "Unchanged: age.md" in output
    assert "Rebuilt" not in output


def test_rebuild_keeps_sources_that_cannot_be_ingested_again(workspace: Workspace) -> None:
    workspace.write("removed.md", "Collateral rules.")
    workspace.write("broken.md", "Late payment fees.")
    workspace.ingest()
    (workspace.documents / "removed.md").unlink()
    workspace.write("broken.md", " ")

    workspace.use_model("model-c")
    assert workspace.ingest() == 1

    store = VectorStore()
    assert store.get_all_sources() == {"removed.md", "broken.md"}
    assert store.search("Collateral rules.")[0].distance == pytest.approx(0, abs=1e-5)
    # The broken file must not look up to date.
    assert store.get_source_hash("broken.md") is None


def test_mismatched_model_cannot_search_or_add(workspace: Workspace) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    chunks = VectorStore().get_all_chunks()

    workspace.use_model("model-b")
    store = VectorStore()

    with pytest.raises(RuntimeError, match="model-a.*model-b"):
        store.search("age")
    with pytest.raises(RuntimeError, match="model-a.*model-b"):
        store.add_chunks(chunks)


def test_failed_rebuild_leaves_the_old_index_usable(workspace: Workspace) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()

    workspace.use_model("model-c")
    store = VectorStore()
    store.embedding_service.fail = True  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="embedding failed"):
        store.rebuild_embeddings()

    workspace.use_model("model-a")
    assert sources(VectorStore().search("applicant age")) == {"age.md"}

    workspace.use_model("model-c")
    assert workspace.ingest() == 0
    assert sources(VectorStore().search("applicant age")) == {"age.md"}


def test_interrupted_rebuild_is_completed_when_reopened(workspace: Workspace) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    # The state left by a crash after the old collection was removed.
    store = VectorStore()
    store.collection.modify(name=f"{COLLECTION}-rebuild")

    assert VectorStore().get_all_sources() == {"age.md"}


def test_index_without_a_recorded_model_is_rebuilt_once(
    workspace: Workspace, capsys: pytest.CaptureFixture[str]
) -> None:
    """Indexes created before the model was recorded must be upgraded."""
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    store = VectorStore()
    records = store.collection.get(include=["documents", "metadatas", "embeddings"])
    store.client.delete_collection(COLLECTION)
    legacy = store.client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    legacy.add(**{key: records[key] for key in ("ids", "documents", "metadatas", "embeddings")})

    # Existing deployments keep answering until they are upgraded.
    assert sources(VectorStore().search("applicant age")) == {"age.md"}
    assert VectorStore().needs_embedding_rebuild() is True

    workspace.ingest()
    assert VectorStore().needs_embedding_rebuild() is False
    capsys.readouterr()
    workspace.ingest()
    assert "Unchanged: age.md" in capsys.readouterr().out


# Index freshness


def test_running_retriever_follows_added_updated_and_deleted_files(workspace: Workspace) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    retriever = open_retriever()

    workspace.write("fees.md", "Late payment fees.")
    workspace.ingest()
    assert "fees.md" in sources(retriever.search("fees"))
    assert sources(retriever.bm25_retriever.search("fees")) == {"fees.md"}

    workspace.write("fees.md", "Collateral valuation.")
    workspace.ingest()
    retriever.search("collateral")
    assert retriever.bm25_retriever.search("fees") == []
    assert sources(retriever.bm25_retriever.search("collateral")) == {"fees.md"}

    (workspace.documents / "fees.md").unlink()
    workspace.ingest("--sync")
    assert sources(retriever.search("collateral")) == {"age.md"}
    assert retriever.bm25_retriever.search("collateral") == []


def test_retriever_started_empty_finds_later_documents(workspace: Workspace) -> None:
    retriever = open_retriever()
    assert retriever.search("age") == []

    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()

    assert sources(retriever.search("age")) == {"age.md"}


def test_unchanged_corpus_does_not_rebuild_the_index(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    retriever = open_retriever()

    def fail(*args: object) -> None:
        raise AssertionError("the index was rebuilt without a change")

    monkeypatch.setattr(BM25Retriever, "build_index", fail)

    assert sources(retriever.search("age")) == {"age.md"}


def test_unchanged_corpus_is_checked_without_reading_the_index(
    workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The freshness check on every query must stay cheap as the index grows."""
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    retriever = open_retriever()

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("the whole index was read for an unchanged corpus")

    monkeypatch.setattr(VectorStore, "get_all_chunks", fail)
    monkeypatch.setattr(VectorStore, "get_chunk_ids", fail)

    for _ in range(3):
        assert sources(retriever.search("age")) == {"age.md"}


def test_every_kind_of_write_changes_the_index_version(workspace: Workspace) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.write("fees.md", "Late payment fees.")
    workspace.ingest()
    store = VectorStore()
    versions = [store.get_index_version()]

    workspace.write("age.md", "Minimum applicant age is 21.")
    workspace.ingest()
    versions.append(store.get_index_version())

    (workspace.documents / "fees.md").unlink()
    workspace.ingest("--sync")
    versions.append(store.get_index_version())

    workspace.use_model("model-b")
    workspace.ingest()
    versions.append(store.get_index_version())

    assert None not in versions
    assert len(set(versions)) == len(versions)
    store.close()


def test_failed_file_does_not_change_the_index_version(workspace: Workspace) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    before = VectorStore().get_index_version()

    workspace.write("empty.md", "")
    assert workspace.ingest() == 1

    assert VectorStore().get_index_version() == before


def test_second_ingestion_run_is_refused_while_one_is_running(workspace: Workspace) -> None:
    """Two runs would each delete chunks the other just wrote."""
    from filelock import FileLock

    workspace.write("age.md", "Minimum applicant age.")
    workspace.index.mkdir(parents=True, exist_ok=True)
    held = FileLock(workspace.index / workspace.script.INGESTION_LOCK_FILE_NAME)

    with held:
        with pytest.raises(SystemExit, match="Another ingestion run"):
            workspace.monkeypatch.setattr(
                sys, "argv", ["ingest_documents.py", "--input", str(workspace.documents)]
            )
            workspace.script.main()

    assert workspace.ingest() == 0
    assert sources(open_retriever().search("age")) == {"age.md"}


def test_retriever_refuses_an_index_rebuilt_for_another_model(workspace: Workspace) -> None:
    """A running API must not compare its query embeddings with another model's vectors."""
    from rag_engine.vectorstore.store import EmbeddingModelMismatchError

    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    retriever = open_retriever()

    workspace.use_model("model-b")
    workspace.ingest()

    with pytest.raises(EmbeddingModelMismatchError):
        retriever.search("age")


OTHER_PROCESS = """
import hashlib, sys
from pathlib import Path
from types import SimpleNamespace
import rag_engine.vectorstore.store as store_module
store_module.get_settings = lambda: SimpleNamespace(
    chroma_persist_directory=Path(sys.argv[1]),
    chroma_collection_name=sys.argv[2],
    retrieval_top_k=20,
)
service = SimpleNamespace(
    model_name="model-a",
    embed_texts=lambda texts: [[1.0] + [0.0] * 63 for _ in texts],
)
store = store_module.VectorStore(service)
"""

DELETE_FEES = 'store.delete_source("fees.md")'

REBUILD_COLLECTION = "store.rebuild_embeddings()"

# Like re-ingesting a file that keeps being edited.
REPLACE_CHUNKS_REPEATEDLY = """
chunk = next(chunk for chunk in store.get_all_chunks() if chunk.source == "fees.md")
for number in range(40):
    digest = hashlib.sha256(str(number).encode()).hexdigest()
    replacement = chunk.model_copy(update={"chunk_id": digest})
    store.replace_source_chunks("fees.md", [replacement], digest)
"""


@pytest.fixture
def run_in_other_process(workspace: Workspace) -> Callable[[str], None]:
    """Change the index from another process, as the ingestion command does."""

    def run(code: str) -> None:
        subprocess.run(
            [sys.executable, "-c", OTHER_PROCESS + code, str(workspace.index), COLLECTION],
            check=True,
            timeout=60,
        )

    return run


def test_dense_search_follows_deletion_by_another_process(
    workspace: Workspace, run_in_other_process: Callable[[str], None]
) -> None:
    """Chroma keeps returning externally deleted chunks until it is reopened."""
    workspace.write("age.md", "Minimum applicant age.")
    workspace.write("fees.md", "Late payment fees.")
    workspace.ingest()
    retriever = open_retriever()
    assert "fees.md" in sources(retriever.search("payment fees"))

    run_in_other_process(DELETE_FEES)

    # Directly on the store first: a deletion can land after the freshness check.
    assert sources(retriever.vector_store.search("payment fees")) == {"age.md"}
    assert sources(retriever.search("payment fees")) == {"age.md"}
    assert retriever.bm25_retriever.search("fees") == []


def test_search_survives_collection_replacement_by_another_process(
    workspace: Workspace, run_in_other_process: Callable[[str], None]
) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.ingest()
    retriever = open_retriever()
    retriever.search("age")

    run_in_other_process(REBUILD_COLLECTION)

    assert sources(retriever.search("age")) == {"age.md"}


def test_concurrent_queries_survive_writes_by_another_process(
    workspace: Workspace, run_in_other_process: Callable[[str], None]
) -> None:
    workspace.write("age.md", "Minimum applicant age.")
    workspace.write("fees.md", "Late payment fees.")
    workspace.ingest()
    retriever = open_retriever()

    def query_until_writer_finishes(writer: Future[None]) -> int:
        count = 0
        while not writer.done() or count == 0:
            assert "age.md" in sources(retriever.search("applicant age"))
            count += 1
        return count

    with ThreadPoolExecutor(max_workers=5) as executor:
        writer = executor.submit(run_in_other_process, REPLACE_CHUNKS_REPEATEDLY)
        readers = [executor.submit(query_until_writer_finishes, writer) for _ in range(4)]

        writer.result()
        # Raises if any query failed while the index was changing.
        assert all(reader.result() > 1 for reader in readers)

    # No deleted chunk came back, and both indexes agree with what is stored.
    assert len(retriever.vector_store.get_chunk_ids()) == 2
    results = retriever.search("late payment fees")
    assert {result.chunk.chunk_id for result in results} == retriever.vector_store.get_chunk_ids()
    assert len(retriever.bm25_retriever.search("fees")) == 1


def test_exact_text_queries_never_fail_on_rounding(workspace: Workspace) -> None:
    texts = [f"Clause {n}: " + " ".join(f"term{n * k}" for k in range(1, 30)) for n in range(1, 25)]
    for number, text in enumerate(texts):
        workspace.write(f"{number}.md", text)
    workspace.ingest()
    store = VectorStore()

    for text in texts:
        results = store.search(text)
        distances = [result.distance for result in results]
        assert results[0].chunk.content == text
        assert distances == sorted(distances)
