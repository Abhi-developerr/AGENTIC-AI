import uuid
import streamlit as st

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from backend import (
    open_graph,
    init_threads_db,
    save_thread,
    get_all_threads,
    load_conversation,
    stream_response
)


# Page configuration
st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="💬"
)


def text_content(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
        )

    return ""


init_threads_db()

st.title("AI Study Assistant")


# Retrieve saved conversations
threads = get_all_threads()


# Initialize active thread
if "thread_id" not in st.session_state:

    if threads:
        st.session_state.thread_id = threads[0][0]

    else:
        st.session_state.thread_id = str(uuid.uuid4())


# Sidebar
st.sidebar.title("Conversations")


# Create new conversation
if st.sidebar.button("New Chat"):

    st.session_state.thread_id = str(uuid.uuid4())

    st.rerun()


# Display previous conversations
for chat_id, title in threads:

    if st.sidebar.button(
        title,
        key=f"chat_{chat_id}"
    ):

        st.session_state.thread_id = chat_id

        st.rerun()


# Current conversation
thread_id = st.session_state.thread_id


# Open graph with SQLite checkpointer
with open_graph() as graph:

    # Restore previous conversation
    messages = load_conversation(
        graph,
        thread_id
    )


    # Display previous messages
    for message in messages:

        if isinstance(message, HumanMessage):

            content = text_content(message.content)
            if content:
                with st.chat_message("user"):
                    st.write(content)

        elif isinstance(message, AIMessage):

            content = text_content(message.content)
            if content:
                with st.chat_message("assistant"):
                    st.write(content)


    # Accept new user message
    user_input = st.chat_input(
        "Type your message..."
    )


    if user_input:

        # Register or update conversation
        save_thread(
            thread_id,
            user_input
        )


        # Display new user message
        with st.chat_message("user"):
            st.write(user_input)


        # Stream AI response
        with st.chat_message("assistant"):

            st.write_stream(
                stream_response(
                    graph,
                    thread_id,
                    user_input
                )
            )


        # Refresh sidebar and saved history
        st.rerun()