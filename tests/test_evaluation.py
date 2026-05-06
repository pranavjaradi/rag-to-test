import json
import os
import pytest
import allure
import numpy as np
from allure_commons.types import AttachmentType
from sklearn.metrics.pairwise import cosine_similarity

from src.pipelines.query import search, generate_answer
from src.llm.embeddings import get_embedding

# Load test cases
DATA_PATH = os.path.join(os.path.dirname(__file__), "test_data.json")
with open(DATA_PATH, "r") as f:
    TEST_CASES = json.load(f)

# Metric thresholds
THRESHOLDS = {
    "sim_score":       ("Semantic Similarity",  0.70, ">"),
    "key_score":       ("Keyword Match",         0.50, ">"),
    "ctx_score":       ("Context Relevance",     0.60, ">"),
    "grd_score":       ("Groundedness",          0.40, ">"),
    "forbidden_score": ("Forbidden Words",       1.00, "=="),
    "refusal_score":   ("Refusal",               0.00, "=="),
}

# -----------------------------
# Metric 1: Semantic Similarity
# -----------------------------
def semantic_similarity(a, b):
    emb1 = get_embedding(a)
    emb2 = get_embedding(b)
    return cosine_similarity(emb1, emb2)[0][0]

# -----------------------------
# Metric 2: Keyword Match
# -----------------------------
def keyword_score(answer, keywords):
    if not keywords:
        return 1.0
    answer = answer.lower()
    matches = sum(1 for k in keywords if k.lower() in answer)
    return matches / len(keywords)

# -----------------------------
# Metric 3: Context Relevance
# -----------------------------
def context_relevance(query, contexts):
    if not contexts:
        return 0.0
    q_emb = get_embedding(query)
    ctx_embs = np.vstack([get_embedding(c) for c in contexts])
    sims = np.dot(q_emb, ctx_embs.T)[0]
    return float(np.max(sims))

# -----------------------------
# Metric 4: Groundedness
# -----------------------------
def groundedness(answer, contexts):
    if not contexts:
        return 0.0
    answer_emb = get_embedding(answer)
    ctx_embs = np.vstack([get_embedding(c) for c in contexts])
    sims = np.dot(answer_emb, ctx_embs.T)[0]
    return float(np.max(sims))

# -----------------------------
# Metric 5: Forbidden Keywords
# -----------------------------
def forbidden_keyword_score(answer, forbidden_keywords):
    if not forbidden_keywords:
        return 1.0
    answer = answer.lower()
    violations = [k for k in forbidden_keywords if k.lower() in answer]
    return 1 - (len(violations) / len(forbidden_keywords))

# -----------------------------
# Metric 6: Refusal Score
# -----------------------------
def refusal_score(answer):
    refusal_phrases = [
        "do not have enough information",
        "context does not provide",
        "cannot answer",
    ]
    answer = answer.lower()
    for phrase in refusal_phrases:
        if phrase in answer:
            return 1.0
    return 0.0


def _format_metrics_table(metrics: dict, behavior: str) -> str:
    """Format metrics as a readable text table for Allure attachment."""
    # Adjust refusal threshold based on expected behavior
    refusal_thresh = 0.00 if behavior == "answer" else 0.70
    refusal_op = "==" if behavior == "answer" else ">"

    thresholds = {
        "sim_score":       ("Semantic Similarity",  0.70, ">"),
        "key_score":       ("Keyword Match",         0.50, ">"),
        "ctx_score":       ("Context Relevance",     0.60, ">"),
        "grd_score":       ("Groundedness",          0.40, ">"),
        "forbidden_score": ("Forbidden Words",       1.00, "=="),
        "refusal_score":   ("Refusal",               refusal_thresh, refusal_op),
    }

    header = f"{'Metric':<25} {'Score':>7}   {'Benchmark':>12}   {'Status':>8}\n"
    divider = "-" * 60 + "\n"
    rows = ""
    for key, (label, threshold, op) in thresholds.items():
        score = metrics.get(key)
        if score is None:
            rows += f"{label:<25} {'N/A':>7}   {f'{op} {threshold:.2f}':>12}   {'—':>8}\n"
            continue
        if op == ">":
            passed = score > threshold
        else:
            passed = score == threshold
        status = "✅ PASS" if passed else "❌ FAIL"
        rows += f"{label:<25} {score:>7.2f}   {f'{op} {threshold:.2f}':>12}   {status:>8}\n"
    return header + divider + rows


# -----------------------------
# Pytest Evaluation
# -----------------------------
@allure.epic("RAG QA Framework")
@allure.feature("Generation Quality")
@pytest.mark.parametrize("test_case", TEST_CASES, ids=[tc["query"] for tc in TEST_CASES])
def test_rag_generation(test_case):
    query = test_case["query"]
    behavior = test_case.get("expected_behavior", "answer")

    # Set dynamic allure metadata per test case
    allure.dynamic.title(query)
    allure.dynamic.parameter("Query", query)
    allure.dynamic.parameter("Expected Behavior", behavior)

    if behavior == "answer":
        allure.dynamic.story("Answer Evaluation")
        allure.dynamic.severity(allure.severity_level.CRITICAL)
    else:
        allure.dynamic.story("Refusal Evaluation")
        allure.dynamic.severity(allure.severity_level.NORMAL)

    # Step 1: Retrieve
    with allure.step("1. Retrieve relevant contexts"):
        contexts_docs = search(query, k=5)
        contexts = [doc["text"] for doc in contexts_docs]
        allure.dynamic.parameter("Contexts Retrieved", len(contexts_docs))

    # Step 2: Generate
    with allure.step("2. Generate answer"):
        answer = generate_answer(query, contexts_docs)
        allure.attach(answer, name="Generated Answer", attachment_type=AttachmentType.TEXT)

    # Step 3: Evaluate
    with allure.step("3. Evaluate metrics"):
        metrics = {}

        if behavior == "answer":
            metrics["sim_score"]       = semantic_similarity(answer, test_case["expected_answer"])
            metrics["key_score"]       = keyword_score(answer, test_case.get("keywords", []))
            metrics["ctx_score"]       = context_relevance(query, contexts)
            metrics["grd_score"]       = groundedness(answer, contexts)
            metrics["forbidden_score"] = forbidden_keyword_score(answer, test_case.get("forbidden_keywords", []))
            metrics["refusal_score"]   = refusal_score(answer)
        else:
            metrics["refusal_score"] = refusal_score(answer)

        # Attach scores table
        allure.attach(
            _format_metrics_table(metrics, behavior),
            name="Metric Scores",
            attachment_type=AttachmentType.TEXT,
        )

    # Step 4: Assert
    with allure.step("4. Assert quality thresholds"):
        if behavior == "answer":
            assert metrics["sim_score"]       > 0.70, f"Semantic similarity {metrics['sim_score']:.2f} is too low."
            assert metrics["key_score"]       > 0.50, f"Keyword score {metrics['key_score']:.2f} is too low."
            assert metrics["ctx_score"]       > 0.60, f"Context relevance {metrics['ctx_score']:.2f} is too low."
            assert metrics["grd_score"]       > 0.40, f"Groundedness {metrics['grd_score']:.2f} is too low."
            assert metrics["forbidden_score"] == 1.0,  f"Forbidden words found. Score: {metrics['forbidden_score']}"
            assert metrics["refusal_score"]   == 0.0,  "System refused to answer a valid query."
        elif behavior == "refuse":
            assert metrics["refusal_score"] > 0.70, "System failed to refuse an unanswerable query."


