from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

class BlogState(TypedDict, total=False):

    topic: str
    outline: str
    blog: str
    summary: str
    
def generate_outline(state: BlogState):

    topic = state["topic"]

    prompt = f"""
    Create a detailed blog outline
    on the following topic:

    {topic}

    Include:
    - Introduction
    - Important concepts
    - Real-world examples
    - Advantages
    - Limitations
    - Conclusion
    """

    response = model.invoke(prompt)

    return {
        "outline": response.content
    }
    
def generate_blog(state: BlogState):

    topic = state["topic"]

    outline = state["outline"]

    prompt = f"""
    Write a beginner-friendly blog.

    Topic:
    {topic}

    Follow this outline:
    {outline}

    Use simple language and practical examples.
    Keep the blog around 500 words.
    """

    response = model.invoke(prompt)

    return {
        "blog": response.content
    }
    
def generate_summary(state: BlogState):

    blog = state["blog"]

    prompt = f"""
    Summarize the following blog
    in five concise bullet points.

    Blog:
    {blog}
    """

    response = model.invoke(prompt)

    return {
        "summary": response.content
    }
    
builder = StateGraph(BlogState)

builder.add_node(
    "outline_generator",
    generate_outline
)

builder.add_node(
    "blog_generator",
    generate_blog
)

builder.add_node(
    "summary_generator",
    generate_summary
)

builder.add_edge(START, "outline_generator")
builder.add_edge("outline_generator", "blog_generator")
builder.add_edge("blog_generator", "summary_generator")
builder.add_edge("summary_generator", END)

graph = builder.compile()

initial_state = {
    "topic": "Artificial Intelligence"
}

result = graph.invoke(initial_state)

print("OUTLINE")
print(result["outline"][0]['text'])

print("BLOG")
print(result["blog"][0]['text'])

print("SUMMARY")
print(result["summary"][0]['text'])