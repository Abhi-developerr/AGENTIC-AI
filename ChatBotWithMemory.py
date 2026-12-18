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


# Step 1: Initialize model

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)


# Step 2: Chatbot node

def chatbot(state: MessagesState):

    system_message = SystemMessage(
        content="""
        You are a technical interview coach.

        Explain concepts from basic to advanced.
        Use Hinglish for explanations.
        Use English for interview-ready answers.
        Provide Java examples where appropriate.
        """
    )

    messages = [
        system_message
    ] + state["messages"]

    response = model.invoke(messages)

    return {
        "messages": [response]
    }


# Step 3: Create graph

builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")

builder.add_edge("chatbot", END)


# Step 4: Create checkpointer

checkpointer = InMemorySaver()


# Step 5: Compile with memory

graph = builder.compile(
    checkpointer=checkpointer
)


# Step 6: Thread configuration

config = {
    "configurable": {
        "thread_id": "placement-chat-1"
    }
}


# Step 7: First conversation

result = graph.invoke(
    {
        "messages": [
            HumanMessage(
                content="My name is Abhishek."
            )
        ]
    },
    config=config
)

# print(result["messages"][-1].content)


# Step 8: Second conversation

result = graph.invoke(
    {
        "messages": [
            HumanMessage(
                content="I am preparing for Java backend placements."
            )
        ]
    },
    config=config
)

# print(result["messages"][-1].content)


# Step 9: Third conversation

result = graph.invoke(
    {
        "messages": [
            HumanMessage(
                content="What is my name and placement goal?"
            )
        ]
    },
    config=config
)

print(result["messages"][-1].content)