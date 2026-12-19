import sqlite3
import time

from pathlib import Path
from contextlib import contextmanager, closing

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState
from langgraph.graph import START, END

from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

def chat_node(state: MessagesState):

    messages = state["messages"]

    response = model.invoke(messages)

    return {
        "messages": [response]
    }
    

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_DB = BASE_DIR / "chat_history.db"
THREADS_DB = BASE_DIR / "threads.db"


builder = StateGraph(MessagesState)

builder.add_node("chatbot", chat_node)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)


@contextmanager
def open_graph():

    with SqliteSaver.from_conn_string(
        str(CHECKPOINT_DB)
    ) as checkpointer:

        graph = builder.compile(
            checkpointer=checkpointer
        )

        yield graph    
        
def load_conversation(graph, thread_id):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    snapshot = graph.get_state(config)

    return snapshot.values.get("messages", [])


def init_threads_db():

    with closing(sqlite3.connect(THREADS_DB)) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS threads (
                thread_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
        """)

        conn.commit()
        
def save_thread(thread_id, first_message):

    title = " ".join(first_message.split())[:40]

    with closing(sqlite3.connect(THREADS_DB)) as conn:

        conn.execute("""
            INSERT INTO threads (
                thread_id,
                title,
                updated_at
            )
            VALUES (?, ?, ?)

            ON CONFLICT(thread_id)
            DO UPDATE SET
                updated_at = excluded.updated_at
        """, (
            thread_id,
            title or "New conversation",
            time.time()
        ))

        conn.commit()
        
def get_all_threads():

    with closing(sqlite3.connect(THREADS_DB)) as conn:

        cursor = conn.execute("""
            SELECT thread_id, title
            FROM threads
            ORDER BY updated_at DESC
        """)

        return cursor.fetchall()                        
    
def stream_response(graph, thread_id, user_input):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    for message_chunk, metadata in graph.stream(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config,
        stream_mode="messages"
    ):

        if (
            metadata.get("langgraph_node") == "chatbot"
            and isinstance(message_chunk.content, str)
            and message_chunk.content
        ):

            yield message_chunk.content    