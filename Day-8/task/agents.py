import logging
from typing import Literal, Optional
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langgraph.types import interrupt
from tools import llm, FEATURES, get_feature_info, get_profile_checklist, search_faq, save_query

log = logging.getLogger("team")


class StudentQuery(BaseModel):
    name: str = Field(description="Student's first name")
    category: Literal[
        "profile", "jobs", "applications", "college", "companies", "other"
    ] = Field(description="Category of the student's query")
    question: str = Field(description="Student's question or request")


class QueryCheck(BaseModel):
    complete: bool = Field(
        description="True only if student name, category and question are ALL given"
    )
    query: Optional[StudentQuery] = Field(
        default=None,
        description="Fill only when complete is true"
    )


SUPPORT_PROMPT = """You are Student Support for CampusBridge, a college-mediated placement portal.

Use get_feature_info, get_profile_checklist and search_faq; never guess.

If a student wants to submit a query, make sure you have their name,
query category and question. Ask for anything missing.

When a query is complete, tell the student that the college placement
cell will review it. Under 60 words."""


support_agent = create_agent(
    model=llm,
    tools=[get_feature_info, get_profile_checklist, search_faq],
    system_prompt=SUPPORT_PROMPT
)

checker = llm.with_structured_output(QueryCheck)


def support(state: dict) -> dict:
    result = support_agent.invoke({
        "messages": [
            {"role": "user", "content": state["message"]}
        ]
    })

    update = {
        "reply": result["messages"][-1].content,
        "done": state.get("done", []) + ["support"]
    }

    check = checker.invoke(state["message"])

    if check.complete and check.query:
        q = check.query.model_dump()
        update["query"] = q

    log.info("support: query=%s", update.get("query"))

    return update


def placement_info(state: dict) -> dict:
    post = llm.invoke([
        (
            "system",
            "You write short, informative placement updates for CampusBridge students. "
            "Under 40 words. Never invent job openings, eligibility criteria or placement offers."
        ),
        ("human", state["message"])
    ]).content

    log.info("placement_info: update drafted")

    return {
        "post": post,
        "reply": "Placement update draft for review:\n" + post,
        "done": state.get("done", []) + ["placement_info"]
    }


def college_approval(state: dict) -> dict:
    decision = interrupt({
        "question": "Approve this student query?",
        "query": state["query"]
    })

    approved = str(decision).strip().lower() in ("yes", "y")

    log.info("college_approval: approved=%s", approved)

    return {"approved": approved}


def operations(state: dict) -> dict:
    q = state["query"]

    save_query(q)

    confirmation = (
        f"CAMPUSBRIDGE QUERY RECORD\n"
        f"Student: {q['name']}\n"
        f"Category: {q['category']}\n"
        f"Question: {q['question']}"
    )

    log.info("operations: query saved for %s", q["name"])

    return {
        "confirmation": confirmation,
        "reply": (
            f"Your query has been recorded, {q['name']}!\n"
            f"{confirmation}\n"
            "The college placement cell can assist you."
        ),
        "done": state.get("done", []) + ["operations"]
    }


def decline(state: dict) -> dict:
    log.info("decline: college rejected query")

    return {
        "reply": (
            "Your query has not been recorded. "
            "Please contact your college placement cell for assistance."
        )
    }