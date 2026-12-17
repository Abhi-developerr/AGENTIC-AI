from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite", 
)

def get_text(response):
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item["text"] if isinstance(item, dict) and "text" in item else str(item)
            for item in content
        )
    return str(content)

class ResumeState(TypedDict, total=False):

    resume: str

    skills_feedback: str

    project_feedback: str

    experience_feedback: str

    presentation_feedback: str

    final_report: str
    
def evaluate_skills(state: ResumeState):

    prompt = f"""
    You are a technical interviewer.

    Evaluate the technical skills
    mentioned in this resume.

    Identify:
    - Strong skills
    - Missing skills
    - Improvement suggestions

    Use only information present
    in the resume.

    Resume:
    {state["resume"]}
    """

    response = model.invoke(prompt)

    return {
        "skills_feedback": get_text(response)
    }
    
def evaluate_projects(state: ResumeState):

    prompt = f"""
    Evaluate the projects mentioned
    in this resume.

    Analyze:
    - Technical complexity
    - Architecture
    - Real-world usefulness
    - Possible improvements

    Do not invent project details.

    Resume:
    {state["resume"]}
    """

    response = model.invoke(prompt)

    return {
        "project_feedback": get_text(response)
    }      


def evaluate_experience(state: ResumeState):

    prompt = f"""
    Evaluate the work experience
    and internship descriptions.

    Identify missing details and
    suggest improvements.

    If no experience is mentioned,
    clearly state that.

    Resume:
    {state["resume"]}
    """

    response = model.invoke(prompt)

    return {
        "experience_feedback": get_text(response)
    }
    

def evaluate_presentation(state: ResumeState):

    prompt = f"""
    Evaluate this resume's textual
    presentation.

    Check:
    - Grammar
    - Clarity
    - Section organization
    - Bullet point quality

    Resume:
    {state["resume"]}
    """

    response = model.invoke(prompt)

    return {
        "presentation_feedback": get_text(response)
    }        
    
    
def generate_report(state: ResumeState):

    prompt = f"""
    Create a combined resume review
    using the following evaluations.

    Technical Skills:
    {state["skills_feedback"]}

    Projects:
    {state["project_feedback"]}

    Experience:
    {state["experience_feedback"]}

    Presentation:
    {state["presentation_feedback"]}

    Generate:

    1. Overall feedback
    2. Strengths
    3. Weaknesses
    4. Top five improvements
    5. Placement preparation suggestions

    Do not invent achievements.
    """

    response = model.invoke(prompt)

    return {
        "final_report": get_text(response)
    }    
    
    # FAN OUT
    
builder = StateGraph(ResumeState)    

builder.add_node("skills", evaluate_skills)
builder.add_node("projects", evaluate_projects)
builder.add_node("experience", evaluate_experience)
builder.add_node("presentation", evaluate_presentation)
builder.add_node("report", generate_report)

builder.add_edge(START, "skills")

builder.add_edge(START, "projects")

builder.add_edge(START, "experience")

builder.add_edge(START, "presentation") 

# FAN IN

builder.add_edge(
    [
        "skills",
        "projects",
        "experience",
        "presentation"
    ],
    "report"
)

builder.add_edge("report", END)

graph = builder.compile()


resume = """
Name: Abhishek

Technical Skills:
Java, Python, Spring Boot,
SQL, MySQL, Docker, JWT

Project:
CodeArena - Online Coding Judge

Developed an online coding platform
using Spring Boot and MySQL.

Implemented:
- JWT authentication
- Role-based authorization
- Docker-based code execution
- Submission queue processing
- Automated test case evaluation
"""

result = graph.invoke({
    "resume": resume
})

print(result["final_report"])