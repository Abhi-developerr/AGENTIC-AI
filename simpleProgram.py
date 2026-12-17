from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class Input(TypedDict):
    number : int
    square : int
    add : int
    multiply : int
    
def square(state : Input):
    square = state['number'] ** 2
    
    return {'square': square}

def add(state : Input):
    add = state['number'] + 10
    
    return {'add': add}

def multiply(state : Input):
    multiply = state['number'] * 5
    
    return {'multiply': multiply}

builder = StateGraph(Input)

builder.add_node("square", square)
builder.add_node("add", add)
builder.add_node("multiply", multiply)

builder.add_edge(START, "square")
builder.add_edge("square", "add")
builder.add_edge("add", "multiply")
builder.add_edge("multiply", END)

graph = builder.compile()

result = graph.invoke({'number': 5})

print(result) 