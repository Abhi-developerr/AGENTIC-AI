from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv

load_dotenv()


# Initialize model

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


# Define state

class InterviewState(TypedDict, total=False):

    topic: str
    explanation: str
    questions: str
    answers: str
    revision: str


# Node 1

def explain_topic(state: InterviewState):

    prompt = f"""
    Explain {state['topic']}
    from basic to interview level.

    Use simple Hinglish and
    practical Java examples.
    """

    response = model.invoke(prompt)

    return {
        "explanation": response.content
    }


# Node 2

def generate_questions(state: InterviewState):

    prompt = f"""
    Generate 10 interview questions
    about the following topic.

    Topic:
    {state['topic']}

    Study material:
    {state['explanation']}

    Include basic and advanced questions.
    """

    response = model.invoke(prompt)

    return {
        "questions": response.content
    }


# Node 3

def generate_answers(state: InterviewState):

    prompt = f"""
    Provide accurate interview-ready
    answers in English.

    Topic:
    {state['topic']}

    Questions:
    {state['questions']}

    Include Java examples where useful.
    """

    response = model.invoke(prompt)

    return {
        "answers": response.content
    }


# Node 4

def generate_revision(state: InterviewState):

    prompt = f"""
    Create concise revision notes
    using the following material.

    Explanation:
    {state['explanation']}

    Interview answers:
    {state['answers']}

    Include important definitions,
    differences and common mistakes.
    """

    response = model.invoke(prompt)

    return {
        "revision": response.content
    }


# Create graph

builder = StateGraph(InterviewState)


# Register nodes

builder.add_node("explain", explain_topic)

builder.add_node("ask", generate_questions)

builder.add_node("answer", generate_answers)

builder.add_node("revise", generate_revision)


# Add edges

builder.add_edge(START, "explain")

builder.add_edge("explain", "ask")

builder.add_edge("ask", "answer")

builder.add_edge("answer", "revise")

builder.add_edge("revise", END)


# Compile

graph = builder.compile()


# Execute

result = graph.invoke({
    "topic": "Spring Security and JWT"
})


# Print output

print(result["explanation"][0]['text'])

print(result["questions"][0]['text'])

print(result["answers"][0]['text'])

print(result["revision"][0]['text'])