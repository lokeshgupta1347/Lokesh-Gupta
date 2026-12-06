# ui.py
import streamlit as st
from app import ask

st.title("Chat with your documents")
question = st.text_input("Ask a question")

if question:
    with st.spinner("Thinking..."):
        answer, chunks = ask(question)
    st.write(answer)

    with st.expander("Sources"):
        for i, c in enumerate(chunks, start=1):
            st.markdown(f"**[{i}] {c['source']}, page {c['page']}** (distance {c['distance']:.2f})")
            st.caption(c["text"])