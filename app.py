"""Streamlit front end.  Run:  streamlit run app.py"""
import streamlit as st

from src import classify, nlp, rag

st.set_page_config(page_title="History AI", page_icon="📜")
st.title("History AI")
ask, era, analyse = st.tabs(["Ask a question", "Guess the era", "Analyse a text"])

with ask:                                               # Gen AI: RAG question answering
    q = st.text_input("Question", "Who founded the Maurya Empire?")
    if st.button("Answer") and q:
        with st.spinner("Searching and writing..."):
            reply, sources = rag.answer(q)
        st.success(reply)
        for i, s in enumerate(sources, 1):
            with st.expander(f"[{i}] {s['title']} (similarity {s['score']:.2f})"):
                st.write(s["text"])
                st.markdown(f"[Wikipedia article]({s['url']})")

with era:                                               # ML: era classifier
    passage = st.text_area("Passage", "The emperor expanded the realm across the Deccan, "
                           "and the nobility held land grants in return for cavalry.", height=150)
    if st.button("Classify") and passage:
        st.bar_chart(classify.predict(passage))

with analyse:                                           # NLP + Gen AI summary
    text = st.text_area("Text", height=220, key="analyse_text")
    if st.button("Analyse") and text:
        st.subheader("Summary")
        st.write(rag.summarize(text))
        st.subheader("Named entities")
        for group, items in nlp.entities(text).items():
            st.write(f"**{group}:** " + ", ".join(f"{name} ({n})" for name, n in items))
        st.subheader("Timeline")
        for year, sentence in nlp.timeline(text):
            st.write(f"**{nlp.fmt_year(year)}** - {sentence}")
