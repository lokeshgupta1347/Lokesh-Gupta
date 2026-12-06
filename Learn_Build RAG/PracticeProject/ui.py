# ui.py
import streamlit as st
from app import ask

st.title("Chat with your documents")

if "history" not in st.session_state:
    st.session_state.history = []          # list of (question, answer)

for q, a in st.session_state.history:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        st.write(a)

question = st.chat_input("Ask a question")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, chunks, standalone = ask(question, st.session_state.history)
        st.write(answer)

        if standalone != question:
            st.caption(f"Searched for: {standalone}")

        with st.expander("Sources"):
            for i, c in enumerate(chunks, start=1):
                st.markdown(f"**[{i}] {c['source']}, page {c['page']}** "
                            f"(distance {c['distance']:.2f})")
                st.caption(c["text"])

    st.session_state.history.append((question, answer))