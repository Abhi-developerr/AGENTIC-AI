from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI 

from langchain_core.messages import HumanMessage

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
)


# Chatbot node

def chatbot(state: MessagesState):

    response = model.invoke(
        state["messages"]
    )

    return {
        "messages": [response]
    }


# Build graph

builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")

builder.add_edge("chatbot", END)


# Configure checkpointer

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)


# Conversation identity

config = {
    "configurable": {
        "thread_id": "chat-101"
    }
}


# Chat loop

while True:

    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config
    )

    print("AI:", result["messages"][-1].content)
