from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt
from tools import llm, save_query

class StudentQuery(BaseModel):
    """A student query submitted to CampusBridge."""
    name: str = Field(description="Student's name")
    category: Literal["profile", "jobs", "applications", "college", "companies", "other"] = Field(description="Query category")
    question: str = Field(description="Student's question")

class CampusBridgeState(TypedDict, total=False):
    message: str
    query: dict
    approved: bool
    reply: str

extractor = llm.with_structured_output(StudentQuery)

def support(state: CampusBridgeState) -> dict:           # Support: prepare a query draft
    query = extractor.invoke(state["message"])
    return {"query": query.model_dump()}

def college_approval(state: CampusBridgeState) -> dict:   # pause and ask the college
    decision = interrupt({"question": "Approve this student query?", "query": state["query"]})
    return {"approved": str(decision).strip().lower() in ("yes", "y")}

def operations(state: CampusBridgeState) -> dict:         # save only after approval
    q = state["query"]
    save_query(q)
    return {"reply": f"Your query has been recorded under {q['category']}. The college placement cell can assist you."}

def decline(state: CampusBridgeState) -> dict:
    return {"reply": "Your query hasn't been recorded. Please contact your college placement cell for assistance."}

def after_approval(state: CampusBridgeState) -> str:
    return "operations" if state["approved"] else "decline"

builder = StateGraph(CampusBridgeState)
builder.add_node("support", support)
builder.add_node("college_approval", college_approval)
builder.add_node("operations", operations)
builder.add_node("decline", decline)

builder.add_edge(START, "support")
builder.add_edge("support", "college_approval")
builder.add_conditional_edges(
    "college_approval",
    after_approval,
    {"operations": "operations", "decline": "decline"}
)
builder.add_edge("operations", END)
builder.add_edge("decline", END)

graph = builder.compile(checkpointer=InMemorySaver())