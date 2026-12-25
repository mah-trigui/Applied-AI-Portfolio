# Portfolio: applied AI project module
from shared.embeddings import embed


def test_embedding_dim():
    assert len(embed(["churn"])[0]) == 384
