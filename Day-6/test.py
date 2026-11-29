!pip install -q langgraph

from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

class CampusBridgeState(TypedDict):
    message: str
    intent: str
    reply: str

class Intent(BaseModel):
    intent: Literal["application", "faq", "other"] = Field(
        description="application = student wants to apply for a placement or needs application assistance; "
                    "faq = asks about profiles, jobs, eligibility, placement policies or platform features; "
                    "other = greetings or anything unrelated to CampusBridge"
    )

classifier = llm.with_structured_output(Intent)
FAQ_PROMPT = """You answer questions for CampusBridge, a college-mediated placement portal.
Use get_feature_info for specific feature information, get_profile_checklist for profile preparation,
and search_faq for CampusBridge information. Never invent information.
If the answer isn't found, say "Please check with your college placement cell."
Under 50 words."""

APPLICATION_PROMPT = """You assist students with placement application-related queries for CampusBridge.
Use search_faq for relevant information and get_feature_info when needed.
Never claim to submit an actual application or access student records.
If information is unavailable, say "Please check with your college placement cell."
Under 60 words."""

faq_agent = create_agent(
    model=llm,
    tools=[search_faq, get_feature_info, get_profile_checklist],
    system_prompt=FAQ_PROMPT
)

application_agent = create_agent(
    model=llm,
    tools=[search_faq, get_feature_info, get_profile_checklist],
    system_prompt=APPLICATION_PROMPT
)
def classify(state: CampusBridgeState) -> dict:
    return {"intent": classifier.invoke(state["message"]).intent}

def ask_agent(agent, message: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": message}]})
    return result["messages"][-1].content

def answer_faq(state: CampusBridgeState) -> dict:
    return {"reply": ask_agent(faq_agent, state["message"])}

def handle_application(state: CampusBridgeState) -> dict:
    return {"reply": ask_agent(application_agent, state["message"])}

def other(state: CampusBridgeState) -> dict:
    return {
        "reply": "Hello from CampusBridge! I can help with profiles, placement opportunities, applications and placement preparation."
    }

def route(state: CampusBridgeState) -> str:
    return state["intent"]

builder = StateGraph(CampusBridgeState)

builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("application", handle_application)
builder.add_node("other", other)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route,
    {
        "application": "application",
        "faq": "faq",
        "other": "other"
    }
)

builder.add_edge("faq", END)
builder.add_edge("application", END)
builder.add_edge("other", END)

graph = builder.compile()

from IPython.display import Image, display
display(Image(graph.get_graph().draw_mermaid_png()))
tests = ["How can I create my profile?",
         "Help me apply for a placement.",
         "Good morning!",
         "Who verifies student profiles?"]

for msg in tests:
    print("\nStudent:", msg)
    for step in graph.stream({"message": msg}, stream_mode="updates"):
        print("  ", step)
