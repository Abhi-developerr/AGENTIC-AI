import os
import uuid

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.checkpoint.sqlite import SqliteSaver

load_dotenv()


# Initialize model
model = ChatGoogleGenerativeAI(
    model=("gemini-3.5-flash-lite"
    )
)


# Chatbot node
def chatbot(state: MessagesState):

    response = model.invoke(
        state["messages"]
    )

    return {
        "messages": [response]
    }


# Create graph
builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)


# Database connection
with SqliteSaver.from_conn_string(
    "chatbot.db"
) as checkpointer:

    graph = builder.compile(
        checkpointer=checkpointer
    )


    # Retrieve existing threads
    threads = sorted({
        checkpoint.config["configurable"]["thread_id"]

        for checkpoint in checkpointer.list(None)
    })


    print("\nAvailable Conversations:")

    for index, thread in enumerate(threads, 1):

        print(f"{index}. {thread}")


    print("Enter a conversation number to resume.")
    print("Press Enter to create a new conversation.")

    choice = input("\nSelect: ").strip()


    # Select existing thread or create new thread
    if choice == "":

        thread_id = str(uuid.uuid4())

    elif choice.isdigit() and 1 <= int(choice) <= len(threads):

        thread_id = threads[int(choice) - 1]

    else:

        print("Invalid selection.")
        raise SystemExit


    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }


    print("\nActive Thread:", thread_id)


    # Restore previous history
    snapshot = graph.get_state(config)

    messages = snapshot.values.get(
        "messages",
        []
    )


    for message in messages:

        print(
            f"{message.type}: {message.content}"
        )


    # Chat loop
    while True:

        user_input = input("\nYou: ")


        if user_input.strip().lower() in ["exit", "quit"]:
            break


        print("AI: ", end="", flush=True)


        # Stream AI response
        for message, metadata in graph.stream(
            {
                "messages": [
                    HumanMessage(
                        content=user_input
                    )
                ]
            },
            config=config,
            stream_mode="messages"
        ):

            if (
                metadata.get("langgraph_node") == "chatbot"
                and isinstance(message.content, str)
            ):

                print(
                    message.content,
                    end="",
                    flush=True
                )


        print()