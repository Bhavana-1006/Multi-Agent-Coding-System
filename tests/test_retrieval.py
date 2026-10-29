import os
import tempfile
import pytest
import numpy as np

from retrieval.embedder import Embedder
from retrieval.vector_store import VectorStore, knowledge_store, vector_store
from Agents.retrieval_agent import RetrievalAgent
from schemas.state import ProjectState


def test_embedder_lazy_loading():
    """Verify that Embedder does not load model weights upon instantiation."""
    embedder = Embedder()
    assert embedder._model is None
    assert embedder._is_loaded is False


def test_embedder_embedding_shapes_and_normalization():
    """Verify embed_text and embed_batch output dimensions and L2 normalization."""
    embedder = Embedder()
    vec = embedder.embed_text("Breadth-first search queue traversal")
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (384,)
    assert vec.dtype == np.float32
    norm = np.linalg.norm(vec)
    assert pytest.approx(norm, rel=1e-3) == 1.0

    batch_vecs = embedder.embed_batch([
        "Dynamic programming tabulation",
        "Two pointers opposite ends",
    ])
    assert isinstance(batch_vecs, np.ndarray)
    assert batch_vecs.shape == (2, 384)
    assert batch_vecs.dtype == np.float32


def test_vector_store_default_index_and_search():
    """Verify build_default_index loads documents and returns scored dictionaries."""
    vs = VectorStore()
    vs.build_default_index()
    assert len(vs.documents) >= 50

    results = vs.search("palindrome string with two pointers", top_k=3)
    assert isinstance(results, list)
    assert len(results) == 3

    top_doc = results[0]
    assert "title" in top_doc
    assert "content" in top_doc
    assert "category" in top_doc
    assert "score" in top_doc
    assert isinstance(top_doc["score"], float)

    # Validate that semantic relevance finds related topics
    matched_text = f"{top_doc['title']} {top_doc['content']}".lower()
    assert "pointer" in matched_text or "palindrome" in matched_text or "string" in matched_text


def test_vector_store_add_documents():
    """Verify adding custom documents and searching against them."""
    vs = VectorStore()
    custom_docs = [
        {
            "title": "Aho-Corasick Automaton",
            "category": "String Algorithms",
            "content": "Aho-Corasick constructs a trie with failure links to match multiple patterns simultaneously in linear time.",
        },
        {
            "title": "Fenwick Tree (Binary Indexed Tree)",
            "category": "Data Structures",
            "content": "Fenwick tree updates elements and computes prefix sums in O(log N) time using bitwise operations on indices.",
        },
    ]
    vs.add_documents(custom_docs)
    assert len(vs.documents) == 2

    results = vs.search("prefix sums binary indexed tree", top_k=1)
    assert len(results) == 1
    assert results[0]["title"] == "Fenwick Tree (Binary Indexed Tree)"
    assert results[0]["score"] > 0.3


def test_vector_store_persistence():
    """Verify save_index and load_index round-trip persistence."""
    with tempfile.TemporaryDirectory() as temp_dir:
        save_path = os.path.join(temp_dir, "test_faiss_index")

        vs1 = VectorStore()
        sample_docs = [
            {
                "title": "Dijkstra Algorithm",
                "category": "Graph Algorithms",
                "content": "Dijkstra computes shortest paths from a single source on non-negative weighted graphs using a min-heap priority queue.",
            },
            {
                "title": "Kruskal Algorithm",
                "category": "Graph Algorithms",
                "content": "Kruskal finds a minimum spanning tree by sorting all edges by weight and adding them using a Disjoint Set Union data structure.",
            },
        ]
        vs1.add_documents(sample_docs)
        vs1.save_index(save_path)

        vs2 = VectorStore()
        vs2.load_index(save_path)

        assert len(vs2.documents) == 2
        res = vs2.search("shortest path priority queue min-heap", top_k=1)
        assert len(res) == 1
        assert res[0]["title"] == "Dijkstra Algorithm"


def test_retrieval_agent_pipeline():
    """Verify RetrievalAgent queries VectorStore and formats state.retrieved_context."""
    agent = RetrievalAgent()
    state = ProjectState(raw_requirement="Implement a function to find the longest palindromic substring efficiently.")
    updated_state = agent.run(state)

    assert updated_state.retrieved_context is not None
    assert len(updated_state.retrieved_context) > 0
    assert "RetrievalAgent" in updated_state.action_history
    assert updated_state.step_count == 1
    assert "palindrome" in updated_state.retrieved_context.lower() or "pointer" in updated_state.retrieved_context.lower()


def test_backward_compatibility_alias():
    """Verify backward-compatible global instances exist and can be called."""
    assert knowledge_store is vector_store
    results = knowledge_store.search("graph traversal breadth first search", top_k=2)
    assert isinstance(results, list)
    assert len(results) == 2
    assert any("bfs" in r["title"].lower() or "breadth" in r["title"].lower() or "graph" in r["category"].lower() for r in results)
