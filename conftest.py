"""Portfolio Root workspace module: conftest.

Create the small fictitious datasets the test suite needs.

Datasets are seeded generators rather than committed files, so a fresh clone
must build them before tests run. This is offline and takes a few seconds.

All data in this workspace is fictitious TelcoNova data."""
# Applied AI Portfolio | portfolio root | conftest (synthetic TelcoNova data)
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent


def pytest_configure(config):
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    corpus = ROOT / "rag_assistant" / "data" / "corpus"
    if not list(corpus.glob("*.md")):
        from rag_assistant.src import make_corpus, make_facts

        make_facts.main()
        make_corpus.main()


@pytest.fixture(scope="session")
def repo_root():
    return ROOT