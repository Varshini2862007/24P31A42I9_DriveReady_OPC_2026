!pip install -q chromadb
import chromadb

FAQS = {
    "profile":       "Students can create profiles by adding skills, academic details, projects and other relevant information.",
    "jobs":          "Students can browse placement opportunities posted by companies.",
    "applications":   "Students can track their application progress through CampusBridge.",
    "college":        "Colleges verify student profiles and mediate the placement process.",
    "companies":      "Companies can post jobs and define eligibility criteria for candidates.",
    "preparation":   "Students can prepare for placements by improving technical skills, communication skills, projects and resume.",
    "resume":         "Students should prepare a resume highlighting their skills, academic details, projects and achievements.",
    "interviews":     "Students can prepare for interviews by practising technical questions, communication and problem solving.",
    "eligibility":   "Companies define eligibility criteria for their job postings. Students should check the criteria for each opportunity.",
    "support":        "For unavailable placement information, students should check with their college placement cell.",
    "skills":          "Students should highlight technical skills, programming languages, tools and relevant soft skills in their profiles.",
    "projects":      "Students can add their academic and personal projects to showcase their practical skills."
}

client = chromadb.Client()
faq = client.get_or_create_collection(name="campusbridge_faq")
faq.upsert(ids=list(FAQS.keys()), documents=list(FAQS.values()))   # upsert = add or update
print(faq.count(), "facts stored")
print(faq.query(query_texts=["Who verifies student profiles?"], n_results=2)["documents"][0])
from langchain.tools import tool

@tool
def search_faq(question: str) -> str:
    """Search CampusBridge information about student profiles, jobs,
    applications, colleges, companies, eligibility and placement preparation.
    Use this tool when answering CampusBridge information questions."""

    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    documents = results["documents"][0]

    if not documents:
        return "Information unavailable. Please check with your college placement cell."

    return "\n".join(documents)
import os
from google.colab import userdata

os.environ["GROQ_API_KEY"] = userdata.get('groqAPI')

from langchain_groq import ChatGroq

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=3
)
from typing import Literal
from pydantic import BaseModel, Field
from langchain.tools import tool

FEATURES = {
    "profile": "Students can create profiles by adding skills, academic details and projects.",
    "jobs": "Students can browse placement opportunities posted by companies.",
    "applications": "Students can track their application progress through CampusBridge.",
    "college": "Colleges verify student profiles and mediate the placement process.",
    "companies": "Companies can post jobs and define eligibility criteria for candidates."
}

class StudentQuery(BaseModel):
    """A student query recorded for CampusBridge support."""
    name: str = Field(description="Student's name")
    category: Literal["profile", "jobs", "applications", "college", "companies", "other"] = Field(description="Query category")
    question: str = Field(description="Student's question")

@tool
def get_feature_info(feature: str) -> str:
    """Get information about a CampusBridge feature.

    Args:
        feature: Feature name, e.g. profile, jobs, applications, college or companies
    """
    info = FEATURES.get(feature.lower().strip())
    if info is None:
        return f"'{feature}' is not available. We have: {', '.join(FEATURES)}."
    return info

@tool
def get_profile_checklist() -> str:
    """Get a checklist of information students should prepare for their placement profile."""
    return (
        "Prepare your academic details, technical skills, projects, "
        "certifications, resume and contact information for your placement profile."
    )

@tool
def log_query(name: str, category: str, question: str) -> str:
    """Save a student query to the Queries sheet.
    Use only when the student explicitly asks to save or log their query."""
    try:
        query = StudentQuery(
            name=name,
            category=category.lower().strip(),
            question=question
        )
    except Exception as e:
        return f"Could not save the query: {e}. Ask the student to correct it."

    ws.append_row([query.name, query.category, query.question])
    return f"Saved query for {query.name} under {query.category}."
!pip install -q langchain-groq

import os
from google.colab import userdata

os.environ["GROQ_API_KEY"] = userdata.get("groqAPI")

from langchain_groq import ChatGroq

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2, max_retries=3)
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

SYSTEM = """ROLE:   You are the friendly AI assistant for CampusBridge,
        a college-mediated placement portal.
RULES:  Use get_feature_info for feature information.
        For CampusBridge information questions, use search_faq
        and answer based on the information it returns.
        Use get_profile_checklist when students ask about profile preparation.
        Never invent job openings, eligibility criteria or application statuses.
        If the answer isn't available, say
        "Please check with your college placement cell."
        Use log_query only when a student explicitly asks to save their query.
        Before log_query, make sure you have name, category and question;
        ask if any information is missing.
FORMAT: Under 60 words, friendly, English or Telugu matching the student."""

agent = create_agent(
    model=llm,
    tools=[get_feature_info, get_profile_checklist, log_query, search_faq],
    system_prompt=SYSTEM,
    checkpointer=InMemorySaver()
)

def chat(thread_id: str, text: str) -> str:
    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": text}]},
            config
        )
        return result["messages"][-1].content
    except Exception as e:
        print("Agent error:", e)
        return "Sorry, I'm a little busy. Please try again in a minute."

print(chat("ravi", "Hi, what can I add to my placement profile?"))
print(chat("ravi", "How can I prepare for placements?"))
print(chat("sravani", "Who verifies student profiles?"))
print(chat("ravi", "What did I ask you first?"))   # memory + RAG together
%%writefile tests.csv
question,must_include
"What can students add to their profiles?","skills"
"Who verifies student profiles?","college"
"How can students track their applications?","applications"
"What can companies specify when posting jobs?","eligibility"
"How can students prepare for placements?","projects"
"Where should I check for unavailable information?","placement cell"
import csv

def run_tests(path="tests.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    passed = 0

    for i, row in enumerate(rows):
        thread_id = f"test-{i}"  # Fresh thread for every question

        result = agent.invoke(
            {"messages": [{"role": "user", "content": row["question"]}]},
            {"configurable": {"thread_id": thread_id}}
        )

        answer = result["messages"][-1].content
        ok = row["must_include"].lower() in answer.lower()

        passed += ok

        print("PASS" if ok else "FAIL", "|", row["question"], "→", answer[:100])

    print(f"\n{passed}/{len(rows)} passed ({passed / len(rows):.0%})")

run_tests()
