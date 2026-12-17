from typing import TypedDict, Literal

from langgraph.graph import StateGraph, START, END

from langchain_google_genai import ChatGoogleGenerativeAI

from pydantic import BaseModel, Field

from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

class SupportState(TypedDict, total=False):

    query: str

    category: str

    response: str
    
    
class Classification(BaseModel):

    category: Literal[
        "billing",
        "technical",
        "general",
        "unknown"
    ] = Field(
        description="Category of customer query"
    )    
    
    
classifier = model.with_structured_output(
    Classification
)    

def classify_query(state: SupportState):

    prompt = f"""
    Classify the customer query into
    exactly one category.

    billing:
    Payment, invoice, refund or charges.

    technical:
    Login errors, bugs or application issues.

    general:
    General product information.

    unknown:
    Unclear or unrelated queries.

    Customer query:
    {state["query"]}
    """

    result = classifier.invoke(prompt)

    return {
        "category": result.category
    }
    
def route_query(state: SupportState):

    return state["category"]    


def technical_support(state: SupportState):

    prompt = f"""
    You are a technical support assistant.

    Provide clear troubleshooting steps
    for the following query:

    {state["query"]}
    """

    response = model.invoke(prompt)

    return {
        "response": response.content
    }

def billing_support(state: SupportState):

    prompt = f"""
    You are a billing support assistant.

    Address the following query:

    {state["query"]}

    Do not invent account details,
    refund status or company policies.
    """

    response = model.invoke(prompt)

    return {
        "response": response.content
    }
    
def general_support(state: SupportState):

    prompt = f"""
    You are a general customer
    support assistant.

    Answer this query clearly:

    {state["query"]}

    Do not invent company-specific facts.
    """

    response = model.invoke(prompt)

    return {
        "response": response.content
    }    
    
def clarification(state: SupportState):

    return {
        "response": (
            "Could you provide more details "
            "about your issue?"
        )
    }    
    
    
builder = StateGraph(SupportState)

builder.add_node(
    "classifier",
    classify_query
)

builder.add_node(
    "billing_node",
    billing_support
)

builder.add_node(
    "technical_node",
    technical_support
)

builder.add_node(
    "general_node",
    general_support
)

builder.add_node(
    "clarification_node",
    clarification
)

builder.add_edge(START, "classifier")

builder.add_conditional_edges(
    "classifier",
    route_query,
    {
        "billing": "billing_node",
        "technical": "technical_node",
        "general": "general_node",
        "unknown": "clarification_node"
    }
)

builder.add_edge("billing_node", END)

builder.add_edge("technical_node", END)

builder.add_edge("general_node", END)

builder.add_edge("clarification_node", END)

graph = builder.compile()

result = graph.invoke({
    "query": "My payment was deducted twice."
})

print(result)