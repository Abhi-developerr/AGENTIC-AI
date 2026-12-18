from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import HumanMessage

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

def chatbot(state: MessagesState):

    messages = state["messages"]

    response = model.invoke(messages)

    return {
        "messages": [response]
    }
    
    
builder = StateGraph(MessagesState)    

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile()

result = graph.invoke({
    "messages": [
        HumanMessage(
            content="What is Spring Boot?"
        )
    ]
})

print(
    result["messages"][-1].content
)