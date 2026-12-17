"""Similarity search, clustering, anti-chaining and folder naming."""
import numpy as np

from core.clustering import cluster_embeddings, match_existing_folders
from core.embedder import EmbeddingRequest, LexicalEmbedder, embed_with_cache, normalize
from core.folder_namer import (ClusterSummary, assign_names, keyword_name, make_unique,
                               summarize_clusters, validate_name)
from core.similarity import knn, neighbour_edges
from integrations.llm_client import LLMError, build_payload, parse_names


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = normalize(rng.normal(size=(3, 32)))
    pts = [centers[c] + rng.normal(scale=0.08, size=32) for c in (0, 0, 0, 1, 1, 1, 2, 2)]
    noise = [rng.normal(size=32) for _ in range(3)]
    return normalize(np.array(pts + noise))


def test_clusters_found_and_noise_left_ungrouped():
    res = cluster_embeddings(_blobs(), k=5, threshold=0.65, cohesion=0.6, min_group=2)
    groups = sorted(sorted(c.members) for c in res.clusters)
    assert groups == [[0, 1, 2], [3, 4, 5], [6, 7]]
    assert set(res.ungrouped) == {8, 9, 10}
    assert all(0 < c.confidence <= 1 for c in res.clusters)


def test_faiss_and_numpy_agree():
    emb = _blobs(1)
    s1, i1, b1 = knn(emb, 4, numpy_cutoff=1000)
    s2, i2, b2 = knn(emb, 4, numpy_cutoff=0)
    assert b1 == "numpy" and b2 in ("faiss", "numpy")
    np.testing.assert_allclose(np.sort(s1, axis=1), np.sort(s2, axis=1), atol=1e-5)


def test_no_chaining_through_intermediate_files():
    # A ~ B ~ C where A and C are unrelated: must not become one group of 3.
    a = np.array([1.0, 0.0, 0.0])
    c = np.array([0.0, 1.0, 0.0])
    b = normalize(a + c)[0]
    emb = normalize(np.array([a, b, c]))
    edges, _ = neighbour_edges(emb, k=2, threshold=0.65, mutual=False)
    assert len(edges) == 2                 # the chain exists in the raw graph
    res = cluster_embeddings(emb, k=2, threshold=0.65, cohesion=0.6, min_group=2)
    for cl in res.clusters:
        assert not {0, 2} <= set(cl.members)


def test_min_group_and_empty_inputs():
    assert cluster_embeddings(np.zeros((0, 4)), min_group=2).clusters == []
    one = normalize(np.ones((1, 4)))
    assert cluster_embeddings(one).ungrouped == [0]
    res = cluster_embeddings(_blobs(), k=5, threshold=0.65, cohesion=0.6, min_group=3)
    assert all(len(c.members) >= 3 for c in res.clusters)


def test_existing_folder_match():
    res = cluster_embeddings(_blobs(), k=5, threshold=0.65, cohesion=0.6, min_group=2)
    folder = res.clusters[0].centroid[None, :]
    matches = match_existing_folders(res.clusters, folder, 0.8)
    assert matches[0] == 0 and matches[1] is None


def test_embedding_cache_reused(db, topic_embedder):
    reqs = [EmbeddingRequest(f"/x/{i}", 1.0, 10, f"resume {i}") for i in range(3)]
    _, new = embed_with_cache(reqs, topic_embedder, db)
    assert new == 3
    _, new = embed_with_cache(reqs, topic_embedder, db)
    assert new == 0 and topic_embedder.calls == 1
    changed = [EmbeddingRequest("/x/0", 2.0, 10, "resume")] + reqs[1:]
    _, new = embed_with_cache(changed, topic_embedder, db)
    assert new == 1


def test_lexical_embedder_normalised():
    v = LexicalEmbedder().encode(["resume job application", "cover letter job", "pizza"])
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert v[0] @ v[1] > v[0] @ v[2]


# ----------------------------------------------------------------------------- naming
def test_validate_name_rules():
    assert validate_name("Deep Learning: Models/") == "Deep Learning Models"
    assert validate_name("Miscellaneous") is None
    assert validate_name("Group 3") is None
    assert validate_name("..") is None
    assert validate_name(42) is None
    assert validate_name("  .hidden") == "hidden"
    assert len(validate_name("x" * 200)) <= 50


def test_make_unique_case_insensitive():
    assert make_unique("Research", {"research"}) == "Research 2"
    assert make_unique("Research", {"Research", "Research 2"}) == "Research 3"


def test_keyword_naming_matches_examples():
    job = ClusterSummary(1, ["resume", "cover", "letter", "job"], ["resume.pdf", "cover_letter.docx"], 2, "pdf")
    ml = ClusterSummary(2, ["transformer", "attention", "torch"], ["attention.py", "transformer.py"], 2, "code")
    shots = ClusterSummary(3, ["screenshot"], ["Screenshot 1.png"], 2, "screenshot")
    other = ClusterSummary(4, ["garden", "tomato"], ["garden.txt"], 2, "text")
    assert keyword_name(job) == "Job Applications"
    assert keyword_name(ml) == "Machine Learning Code"
    assert keyword_name(shots) == "Screenshots"
    assert keyword_name(other) == "Garden Tomato Notes"


def test_summaries_and_llm_fallback():
    names = ["resume.pdf", "cover_letter.docx", "attention.py", "transformer.py"]
    texts = ["resume experience job", "cover letter job application", "attention torch", "transformer torch"]
    sums = summarize_clusters(texts, names, ["pdf", "document", "code", "code"], [[0, 1], [2, 3]])
    assert sums[0].file_count == 2 and "job" in sums[0].keywords
    llm = {"1": "Career Documents", "2": "Group 1"}       # second is invalid -> fallback
    result = assign_names(sums, llm, existing_names={"Career Documents"})
    assert result[1] == "Career Documents 2"
    assert result[2] == "Machine Learning Code"


def test_llm_payload_has_only_metadata():
    s = ClusterSummary(1, ["a"], ["a.pdf"], 3, "pdf").to_llm_dict()
    assert set(s) == {"cluster_id", "keywords", "representative_files", "file_count"}
    assert '"file_count": 3' in build_payload([s])


def test_parse_llm_output():
    assert parse_names('```json\n{"1": "Research Papers"}\n```') == {"1": "Research Papers"}
    assert parse_names('{"clusters": {"2": "X"}}') == {"2": "X"}
    try:
        parse_names("no json here")
        assert False
    except LLMError:
        pass


def test_large_topic_not_fragmented_by_small_k():
    rng = np.random.default_rng(3)
    centers = normalize(rng.normal(size=(2, 48)))
    pts = [centers[i % 2] + rng.normal(scale=0.07, size=48) for i in range(120)]
    res = cluster_embeddings(normalize(np.array(pts)), k=4, threshold=0.65, cohesion=0.6)
    assert len(res.clusters) == 2
    assert sorted(len(c.members) for c in res.clusters) == [60, 60]
