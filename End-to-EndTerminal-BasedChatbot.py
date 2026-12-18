from uuid import uuid4

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.checkpoint.memory import InMemorySaver


load_dotenv()


# Initialize LLM

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)


# Define chatbot node

def chatbot(state: MessagesState):

    system_message = SystemMessage(
        content=(
            "You are a helpful technical interview coach. "
            "Explain concepts in simple Hinglish."
        )
    )

    response = model.invoke(
        [system_message] + state["messages"]
    )

    return {
        "messages": [response]
    }


# Create graph

builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")

builder.add_edge("chatbot", END)


# Add memory

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)


# Create conversation config

def create_config():

    return {
        "configurable": {
            "thread_id": str(uuid4())
        }
    }


config = create_config()


# Start chatbot

print("AI Placement Assistant")

print("Type /exit to stop.")

print("Type /new to start a new conversation.")

print("Type /history to view conversation history.")


while True:

    user_input = input("\nYou: ").strip()


    # Exit chatbot

    if user_input == "/exit":

        print("AI: Goodbye!")

        break


    # Create new conversation

    if user_input == "/new":

        config = create_config()

        print("New conversation started.")

        continue


    # Inspect current history

    if user_input == "/history":

        snapshot = graph.get_state(config)

        for message in snapshot.values.get("messages", []):

            print(
                f"{message.type}: {message.content}"
            )

        continue


    # Ignore empty input

    if not user_input:

        continue


    # Execute graph

    try:

        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=user_input
                    )
                ]
            },
            config=config
        )

        ai_response = result["messages"][-1].content

        print(f"\nAI: {ai_response}")

    except Exception as error:

        print(f"Request failed: {type(error).__name__}")