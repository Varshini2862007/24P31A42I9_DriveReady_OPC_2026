import json
import logging
from typing import Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from tools import llm
from agents import support, placement_info, college_approval, operations, decline

log = logging.getLogger("team")


class TeamState(TypedDict, total=False):
    message: str
    reply: str
    query: dict
    approved: bool
    confirmation: str
    post: str
    done: list
    next: str


class Decision(BaseModel):
    next: Literal["support", "placement_info", "FINISH"]
    reason: str = Field(description="One short reason")


SUPERVISOR_PROMPT = """You manage the CampusBridge AI Assistant team.
Choose who works next.

- placement_info: The COLLEGE asks for a placement announcement,
  update or promotional post (messages starting with "College:").
- support: A STUDENT asks a question or wants to submit a query.
- FINISH: The request has been fully handled.

Each worker acts at most once per request."""


decider = llm.with_structured_output(Decision)


def supervisor(state: TeamState) -> dict:
    done = state.get("done", [])

    if "approved" in state:
        nxt, why = "FINISH", "query handled"

    elif "operations" in done:
        nxt, why = "FINISH", "query recorded"

    elif "decline" in done:
        nxt, why = "FINISH", "query declined"

    elif "placement_info" in done:
        nxt, why = "FINISH", "placement update drafted"

    elif "support" in done:
        if state.get("query"):
            nxt, why = "college_approval", "student query is ready"
        else:
            nxt, why = "FINISH", "student query answered"

    else:
        summary = {
            "message": state["message"],
            "done": done,
            "has_query": "query" in state
        }

        d = decider.invoke([
            ("system", SUPERVISOR_PROMPT),
            ("human", json.dumps(summary))
        ])

        nxt, why = d.next, d.reason

    log.info("supervisor -> %s (%s)", nxt, why)

    return {"next": nxt}


def route(state: TeamState) -> str:
    return state["next"]


def after_approval(state: TeamState) -> str:
    return "operations" if state["approved"] else "decline"


builder = StateGraph(TeamState)

for name, fn in [
    ("supervisor", supervisor),
    ("support", support),
    ("placement_info", placement_info),
    ("college_approval", college_approval),
    ("operations", operations),
    ("decline", decline)
]:
    builder.add_node(name, fn)


builder.add_edge(START, "supervisor")

builder.add_conditional_edges(
    "supervisor",
    route,
    {
        "support": "support",
        "placement_info": "placement_info",
        "college_approval": "college_approval",
        "FINISH": END
    }
)

builder.add_conditional_edges(
    "college_approval",
    after_approval,
    {
        "operations": "operations",
        "decline": "decline"
    }
)

for name in ["support", "placement_info", "operations", "decline"]:
    builder.add_edge(name, "supervisor")


graph = builder.compile(checkpointer=InMemorySaver())