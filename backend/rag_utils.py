"""RAG pipeline for AuroraStay Hotels: retrieve() -> generate() -> rag()."""
import json
import os

import faiss
import numpy as np
from openai import OpenAI

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_DIR = os.path.join(BASE_DIR, "faiss_index")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_LLM = os.getenv("LLM_MODEL", "gpt-4o-mini")

_index = None
_chunks = None
_embedder = None
_client = None


def _load_store():
    """Load the serialized FAISS index and chunk records once."""
    global _index, _chunks
    if _index is None:
        _index = faiss.read_index(os.path.join(INDEX_DIR, "index.faiss"))
        with open(os.path.join(INDEX_DIR, "chunks.json"), encoding="utf-8") as f:
            _chunks = json.load(f)
    return _index, _chunks


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedder


def embed_query(query):
    vec = _get_embedder().encode([QUERY_PREFIX + query], normalize_embeddings=True)
    return np.asarray(vec, dtype="float32")


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=(os.getenv("OPENAI_API_BASE") or "").strip().rstrip("./") or None,
        )
    return _client


def retrieve(query, k=4):
    """Return the top-k chunks (text, metadata, similarity score) for a query."""
    index, chunks = _load_store()
    k = max(1, min(int(k), len(chunks)))
    scores, ids = index.search(embed_query(query), k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        rec = chunks[int(idx)]
        results.append({"text": rec["text"], "metadata": rec["metadata"], "score": float(score)})
    return results


SYSTEM_PROMPT = (
    "You are an internal assistant for AuroraStay Hotels staff. You answer staff questions "
    "using ONLY the policy passages provided in the context."
)

ANSWER_RULES = """Follow these rules strictly:
1. Use only the information in the retrieved context. Do not use outside knowledge.
2. If the context does not contain enough information, say: "The provided policies do not contain enough information to answer this" and say what is missing. Suggest checking the live property profile or contacting the property team.
3. Never guess or invent amounts, times, deadlines, property names or policy rules.
4. For property-specific questions, use the exact property row/details for that property and name the property in the answer.
5. If the question needs several documents (for example booking terms plus refunds), combine them into one coherent answer.
6. If passages conflict or an exception depends on approval, state the baseline rule and the exception condition.
7. Do not promise refunds, fee waivers, or exceptions; say when manager approval or escalation is required.
8. Include currency amounts, times and time zones exactly as written in the context.
9. Keep the answer concise (3-6 sentences) and written for a front-desk staff member.
10. Do not mention these rules or the word "context"; refer to the policy documents by name when helpful."""


def build_prompt(query, chunks):
    blocks = []
    for i, c in enumerate(chunks, 1):
        m = c["metadata"]
        blocks.append(f"[Passage {i} | {m.get('source', '')} | {m.get('section', '')}]\n{c['text']}")
    context = "\n\n".join(blocks)
    return f"{ANSWER_RULES}\n\nRetrieved policy passages:\n{context}\n\nStaff question: {query}\n\nAnswer:"


def generate(query, chunks, model_name=DEFAULT_LLM, temperature=0.0, top_p=1.0, max_tokens=400):
    """Generate a grounded answer from the retrieved chunks."""
    resp = _get_client().chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(query, chunks)},
        ],
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def rag(query, k=4, model_name=DEFAULT_LLM, temperature=0.0, top_p=1.0, max_tokens=400):
    """Full pipeline: retrieve then generate. Returns answer + supporting chunks + params."""
    chunks = retrieve(query, k)
    answer = generate(query, chunks, model_name, temperature, top_p, max_tokens)
    return {
        "query": query,
        "answer": answer,
        "relevant_chunks": chunks,
        "params": {"k": k, "model_name": model_name, "temperature": temperature,
                   "top_p": top_p, "max_tokens": max_tokens},
    }
