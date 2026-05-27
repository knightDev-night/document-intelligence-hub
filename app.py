from __future__ import annotations

import argparse
import streamlit as st
from rag import answer_question

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_dir", type=str, default="data/chroma")
    parser.add_argument("--collection", type=str, default="policies")
    args, _ = parser.parse_known_args()

    st.set_page_config(page_title="Academic Policy Advisor (RAG)", layout="wide")
    st.title("🎓 Academic Policy Advisor Chatbot (RAG)")
    st.caption("Grounded answers from your uploaded policy documents, with evidence + citations.")

    with st.sidebar:
        st.header("Settings")
        k = st.slider("Top-K retrieved chunks", 2, 10, 5, 1)
        st.markdown("**Best quality:** set an OpenAI key in your terminal.")
        st.code("export OPENAI_API_KEY='...'", language="bash")

    if "history" not in st.session_state:
        st.session_state.history = []

    question = st.chat_input("Ask a question about the policies…")
    if question:
        st.session_state.history.append(("user", question))
        with st.spinner("Retrieving evidence + generating answer…"):
            answer, evidence, prompt = answer_question(args.db_dir, question, k=k, collection=args.collection)
        st.session_state.history.append(("assistant", answer))

    # Chat rendering
    for role, msg in st.session_state.history:
        with st.chat_message(role):
            st.markdown(msg)

    st.divider()
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("🔎 Retrieved evidence (Top-K)")
        if question:
            for i, ch in enumerate(evidence, start=1):
                st.markdown(f"**{i}. {ch.source_file} — page {ch.page} — score {ch.score:.3f}**")
                st.write(ch.text[:900] + ("…" if len(ch.text) > 900 else ""))
                st.markdown("---")
        else:
            st.info("Ask a question to see retrieved evidence here.")
    with col2:
        st.subheader("🧠 Prompt (for transparency)")
        if question:
            st.code(prompt, language="text")
        else:
            st.info("Ask a question to see the exact prompt used.")

if __name__ == "__main__":
    main()
