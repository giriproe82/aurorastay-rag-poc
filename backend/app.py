"""Flask REST API for the AuroraStay RAG application."""
from flask import Flask, jsonify, request

import rag_utils

app = Flask(__name__)


def _params(data):
    return dict(
        k=int(data.get("k", 4)),
        model_name=data.get("model_name", rag_utils.DEFAULT_LLM),
        temperature=float(data.get("temperature", 0.0)),
        top_p=float(data.get("top_p", 1.0)),
        max_tokens=int(data.get("max_tokens", 400)),
    )


def _get_query():
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return None, data, (jsonify({"error": "Field 'query' is required."}), 400)
    return query, data, None


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/v1/relevant_chunks", methods=["POST"])
def relevant_chunks():
    """Retrieval only: useful for debugging the embedding model and chunking."""
    query, data, err = _get_query()
    if err:
        return err
    k = int(data.get("k", 4))
    return jsonify({"query": query, "k": k, "relevant_chunks": rag_utils.retrieve(query, k)})


@app.route("/v1/answer", methods=["POST"])
def answer():
    """Answer only (supporting chunks are not returned)."""
    query, data, err = _get_query()
    if err:
        return err
    result = rag_utils.rag(query, **_params(data))
    return jsonify({"query": query, "answer": result["answer"], "params": result["params"]})


@app.route("/v1/answer_with_relevant_chunks", methods=["POST"])
def answer_with_relevant_chunks():
    """Full RAG: answer plus the supporting chunks and the parameters used."""
    query, data, err = _get_query()
    if err:
        return err
    return jsonify(rag_utils.rag(query, **_params(data)))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
