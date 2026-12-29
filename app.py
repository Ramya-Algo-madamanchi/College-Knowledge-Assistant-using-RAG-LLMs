import logging
import time
import streamlit as st

st.set_page_config(
    page_title="GITAM | Knowledge Assistant",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
<style>

[data-testid="stMainBlockContainer"] {
    max-width: 850px;
    padding-top: 3rem;
}

h1 {
    letter-spacing: -0.04em;
}

.brand {
    color: #087f78;
    font-weight: 800;
    font-size: 14px;
    letter-spacing: 0.14em;
    margin-bottom: 10px;
}

.rule {
    height: 4px;
    background: linear-gradient(
        90deg,
        #087f78 85%,
        #bf4250 85%
    );
    border-radius: 8px;
    margin-bottom: 1.4rem;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #80808030;
}

[data-testid="stChatMessage"] {
    border-radius: 16px;
    padding: 18px;
    margin-bottom: 12px;
    border: 1px solid #80808025;
}

.stButton > button {
    border-radius: 12px;
    min-height: 48px;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border-color: #087f78;
    color: #087f78;
}

.stButton > button[kind="primary"] {
    background-color: #087f78;
    border: none;
    color: white;
}

.stButton > button[kind="primary"]:hover {
    background-color: #066b64;
    color: white;
}

[data-testid="stChatInput"] {
    border-radius: 18px;
}

[data-testid="stExpander"] {
    border-radius: 12px;
}

</style>

<div class="rule"></div>

<div class="brand">
    GITAM &nbsp; / &nbsp; STUDENT DESK
</div>

""",
    unsafe_allow_html=True,
)
st.title("College Knowledge Assistant")
st.caption(
    "Your AI-powered assistant for academic regulations, "
    "syllabi, calendars and examinations."
)
if "history" not in st.session_state:
    st.session_state.history = []
history = st.session_state.history
with st.sidebar:
    st.header("🎓 GITAM")
    st.caption("College Knowledge Assistant")
    st.divider()
    if st.button("＋ New Chat", type="primary", use_container_width=True):
        history.clear()
    st.divider()
    st.subheader("Explore")
    st.markdown("""
    📘 Academic Regulations

    📅 Academic Calendars

    📚 Course Syllabi

    📝 Examination Timetables

    🎯 Credit Requirements

    📋 Student Guidelines
    """)
    st.divider()
    st.subheader("Session Overview")
    st.metric(label="Questions Asked", value=len(history))
    st.divider()
    st.subheader("For better answers")
    st.caption(
        "Include your programme, academic year, "
        "semester and course code when relevant."
    )
    st.caption(
        "Each question is answered independently. "
        "Include relevant details in follow-up questions."
    )
    st.info(
        "Verify important academic information " "using the cited official documents."
    )
    st.divider()
    st.caption("Student Capstone Project")
    st.caption("Powered by Llama 3.2 and Hybrid RAG")
SUGGESTED_QUESTIONS = [
    "How many credits are required to complete " "the B.Tech programme?",
    "What is the minimum CGPA required " "to obtain a B.Tech degree?",
    "How many programme core credits are required " "for B.Tech CSE AI and ML 2025-26?",
    "What are the eligibility conditions " "for the award of a B.Tech degree?",
]


def display_sources(sources):
    if not sources:
        return
    with st.expander(f"📄 View Sources ({len(sources)})"):
        for index, metadata in enumerate(sources, start=1):
            source = metadata.get("source", "Unknown document")
            page = metadata.get("page", "Unknown")
            section = metadata.get("section", "")
            document_type = metadata.get("document_type", "")
            st.text(f"{index}. {source}")
            st.caption(f"Page {page}")
            if section:
                st.caption(f"Section: {section}")
            if document_type:
                st.caption(f"Document type: " f"{str(document_type).title()}")
            if index < len(sources):
                st.divider()


def show_turn(turn):
    with st.chat_message("user", avatar="👤"):
        st.text(turn["question"])
    with st.chat_message("assistant", avatar="🎓"):
        if turn.get("error"):
            st.error(turn["error"])
            return
        answer = turn["answer"]
        sources = turn["sources"]
        st.markdown(answer)
        if sources:
            display_sources(sources)
        st.caption(f"⏱ Response time · " f"{turn['seconds']:.2f} seconds")


for turn in history:
    show_turn(turn)
question = st.chat_input("Ask a question about GITAM...")
if not history:
    st.markdown("")
    st.subheader("How can I help you today?")
    st.write(
        "Get answers grounded in the available "
        "GITAM academic documents, with references "
        "to supporting pages."
    )
    st.markdown("")
    st.caption("SUGGESTED QUESTIONS")
    for example in SUGGESTED_QUESTIONS:
        if st.button(example, use_container_width=True):
            question = example
    st.markdown("")
    st.caption(
        "AI-generated answers may contain mistakes. "
        "Please verify important information."
    )
if question and question.strip():
    question = question.strip()
    turn = {"question": question}
    with st.chat_message("user", avatar="👤"):
        st.text(question)
    with st.spinner("Searching college documents and " "preparing your answer..."):
        start_time = time.perf_counter()
        try:
            from src.retrieval.rag import generate_answer

            answer, sources = generate_answer(question)
            response_time = time.perf_counter() - start_time
            turn.update(
                {"answer": answer, "sources": sources or [], "seconds": response_time}
            )
        except Exception:
            logging.exception("GITAM assistant request failed")
            turn["error"] = (
                "Unable to process your question. "
                "Please check the application terminal "
                "and Ollama connection, then try again."
            )
    history.append(turn)
    st.rerun()
