from typing import TypedDict, Literal

from langgraph.graph import StateGraph, START, END

from langgraph.checkpoint.memory import InMemorySaver

from langgraph.types import interrupt, Command

class State(TypedDict, total=False):
    request: str
    draft: str
    status: str
    
def draft_email(state: State):

    draft = (
        "Dear Professor, "
        "I request leave for tomorrow. "
        "Thank you."
    )

    return {"draft": draft}    

def review_email(state: State) -> Command[Literal["send_email", "cancel_email"]]:

    decision = interrupt({
        "question": "Approve this email?",
        "draft": state["draft"]
    })

    if decision is True:
        return Command(goto="send_email")

    return Command(goto="cancel_email")


def send_email(state: State):

    return {
        "status": "SENT"
    }
    
def cancel_email(state: State):

    return {
        "status": "CANCELLED"
    }    
    
builder = StateGraph(State)

builder.add_node("draft_email", draft_email)
builder.add_node("review_email", review_email)
builder.add_node("send_email", send_email)
builder.add_node("cancel_email", cancel_email)

builder.add_edge(START, "draft_email")

builder.add_edge("draft_email", "review_email")

builder.add_edge("send_email", END)
builder.add_edge("cancel_email", END)

graph = builder.compile(
    checkpointer=InMemorySaver()
)
config = {
    "configurable": {
        "thread_id": "email-1"
    }
}

result = graph.invoke(
    {
        "request": "Request leave for tomorrow",
        "status": "PENDING"
    },
    config=config
)

print(result["__interrupt__"][0].value)

choice = input("Approve email? (yes/no): ")

approved = choice.strip().lower() == "yes"

final_result = graph.invoke(
    Command(resume=approved),
    config=config
)

print(final_result)