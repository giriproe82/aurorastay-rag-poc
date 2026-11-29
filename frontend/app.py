"""Streamlit UI for AuroraStay staff to query the RAG backend."""
import os

import requests
import streamlit as st

st.set_page_config(page_title="AuroraStay Policy Assistant", page_icon="🏨", layout="wide")

st.title("🏨 AuroraStay Policy Assistant")
st.caption("Internal POC: answers are generated only from AuroraStay policy documents.")

with st.sidebar:
    st.header("Parameters")
    backend_url = st.text_input("Backend URL", os.getenv("BACKEND_URL", "http://localhost:8000"))
    k = st.slider("Number of chunks to retrieve (k)", 1, 10, 4)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05)
    top_p = st.slider("Top-p", 0.1, 1.0, 1.0, 0.05)
    max_tokens = st.slider("Max tokens", 100, 1000, 400, 50)
    mode = st.radio("Response mode", ["Answer only", "Answer + Relevant Chunks"], index=0)

query = st.text_area("Ask a question about AuroraStay policies",
                     placeholder="e.g. Is breakfast free at the Miami Brickell property?", height=100)

if st.button("Submit", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        payload = {"query": query.strip(), "k": k, "temperature": temperature,
                   "top_p": top_p, "max_tokens": max_tokens}
        endpoint = "/v1/answer" if mode == "Answer only" else "/v1/answer_with_relevant_chunks"
        try:
            with st.spinner("Searching policies and generating answer..."):
                resp = requests.post(backend_url.rstrip("/") + endpoint, json=payload, timeout=120)
                resp.raise_for_status()
                data = resp.json()
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not reach the backend: {exc}")
        else:
            st.subheader("Answer")
            st.write(data["answer"])
            if mode != "Answer only":
                st.subheader("Supporting chunks")
                for i, ch in enumerate(data.get("relevant_chunks", []), 1):
                    meta = ch.get("metadata", {})
                    label = f"Chunk {i} | {meta.get('source', '')} | {meta.get('section', '')} | score {ch.get('score', 0):.3f}"
                    with st.expander(label):
                        st.markdown(ch["text"])
