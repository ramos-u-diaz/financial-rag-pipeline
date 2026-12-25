import os
import uuid

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Set API_URL in .env to use a deployed API instead of the local one
API_URL = os.getenv("API_URL", "http://localhost:8000")


def start_new_chat():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


def ask_api(question, company):
    """Returns a chat message dict with the answer, or with an error to display."""
    try:
        response = requests.post(
            f"{API_URL}/query",
            json={"question": question, "company": company, "thread_id": st.session_state.thread_id},
            timeout=90,  # comparisons research several companies
        )
        response.raise_for_status()
        result = response.json()
    except requests.exceptions.ConnectionError:
        return {"role": "assistant", "error": f"Could not reach the API at {API_URL}. Is it running?"}
    except requests.exceptions.Timeout:
        return {"role": "assistant", "error": "The request timed out. Please try again."}
    except requests.exceptions.RequestException:
        return {"role": "assistant", "error": f"The API returned an error ({response.status_code})."}

    return {
        "role": "assistant",
        "content": result["answer"],
        "understood_as": result["standalone_question"] if result["standalone_question"] != question else None,
        "sources": result["sources"],
    }


def escape_dollars(text):
    """Streamlit treats $...$ as a math formula, which garbles dollar amounts."""
    return text.replace("$", "\\$")


def show_message(message):
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["error"])
            return
        if message.get("understood_as"):
            st.caption(f"Understood as: {escape_dollars(message['understood_as'])}")
        st.markdown(escape_dollars(message["content"]))

        # Several chunks can come from one page, so list each page once
        pages = sorted({(s["company"], s["page_number"]) for s in message.get("sources", [])})
        if pages:
            with st.expander("Pages searched"):
                for company in sorted({c for c, _ in pages}):
                    st.markdown(f"**{company} 10-K:** " + ", ".join(str(p) for c, p in pages if c == company))


st.set_page_config(page_title="Financial Document Q&A", page_icon="📊", layout="centered")

if "thread_id" not in st.session_state:
    start_new_chat()

with st.sidebar:
    st.button("New chat", on_click=start_new_chat, use_container_width=True)
    selected_company = st.selectbox(
        "Company",
        options=["Auto-detect", "Apple", "Allstate", "Progressive"],
        help="Auto-detect works out the company from your question. Pick one to search only that filing.",
    )
    st.markdown("**Documents:** 2025 10-K filings from Apple, Allstate, and Progressive")

st.title("📊 Financial Document Q&A")
st.caption('Try "Which company had the highest revenue in 2025?", then "What about net income?"')

for message in st.session_state.messages:
    show_message(message)

if question := st.chat_input("Ask about a 10-K filing"):
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    show_message(user_message)

    with st.spinner("Searching the filings..."):
        reply = ask_api(question, None if selected_company == "Auto-detect" else selected_company)
    st.session_state.messages.append(reply)
    show_message(reply)
