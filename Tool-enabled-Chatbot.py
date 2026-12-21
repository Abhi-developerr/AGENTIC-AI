from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.tools import tool

from langchain_core.messages import HumanMessage, SystemMessage

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.prebuilt import (
    ToolNode,
    tools_condition
)

load_dotenv()

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""

    return a + b


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""

    return a * b


@tool
def divide(a: int, b: int) -> float:
    """Divide two integers."""

    return a / b


tools = [
    add,
    multiply,
    divide
]

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

model_with_tools = model.bind_tools(tools)

def chatbot(state: MessagesState):

    system_message = SystemMessage(
        content=(
            "You are a helpful assistant. "
            "Use the provided tools for arithmetic "
            "calculations."
        )
    )

    response = model_with_tools.invoke(
        [system_message] + state["messages"]
    )

    return {
        "messages": [response]
    }
    
    
    
builder = StateGraph(MessagesState)


builder.add_node(
    "chatbot",
    chatbot
)


builder.add_node(
    "tools",
    ToolNode(
        tools,
        handle_tool_errors=(
            "Tool failed. Check your inputs."
        )
    )
)


builder.add_edge(
    START,
    "chatbot"
)


builder.add_conditional_edges(
    "chatbot",
    tools_condition
)


builder.add_edge(
    "tools",
    "chatbot"
)


graph = builder.compile()    

result = graph.invoke(
    {
        "messages": [
            HumanMessage(
                content="What is 25 multiplied by 12?"
            )
        ]
    },
    config={
        "recursion_limit": 12
    }
)


for message in result["messages"]:

    message.pretty_print()