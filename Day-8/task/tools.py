import csv
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()  # reads GROQ_API_KEY from .env

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_retries=3
)


# CampusBridge features
FEATURES = {
    "profile": "Students can create profiles by adding skills, academic details, projects and other relevant information.",
    "jobs": "Students can browse placement opportunities posted by companies.",
    "applications": "Students can track their application progress through CampusBridge.",
    "college": "Colleges verify student profiles and mediate the placement process.",
    "companies": "Companies can post jobs and define eligibility criteria for candidates.",
    "preparation": "Students can prepare for placements by improving technical skills, communication skills, projects and resume.",
    "resume": "Students should prepare a resume highlighting their skills, academic details, projects and achievements.",
    "interviews": "Students can prepare for interviews by practising technical questions, communication and problem solving.",
    "eligibility": "Companies define eligibility criteria for their job postings. Students should check the criteria for each opportunity.",
    "support": "For unavailable placement information, students should check with their college placement cell.",
    "skills": "Students should highlight technical skills, programming languages, tools and relevant soft skills in their profiles.",
    "projects": "Students can add their academic and personal projects to showcase their practical skills."
}


def save_query(query: dict, path: str = "data/student_queries.csv") -> None:
    """Append one approved student query to the queries file."""
    os.makedirs("data", exist_ok=True)

    is_new = not os.path.exists(path)

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["name", "category", "question"]
        )

        if is_new:
            writer.writeheader()

        writer.writerow(query)


import chromadb
from langchain.tools import tool


# CampusBridge FAQ knowledge base
FAQS = {
    "profile": "Students can create profiles by adding their personal details, academic information, technical skills and projects.",
    "jobs": "Students can browse placement opportunities posted by registered companies.",
    "applications": "Students can track their placement application status through CampusBridge.",
    "college": "Colleges verify student profiles and mediate the placement process.",
    "companies": "Companies can post placement opportunities and define eligibility criteria.",
    "eligibility": "Students must check the eligibility requirements specified by companies before applying.",
    "resume": "Students should prepare a resume highlighting their academic details, technical skills, projects and achievements.",
    "interviews": "Students can prepare for interviews by practising technical questions, communication and problem solving.",
    "preparation": "Students should improve their technical knowledge, communication skills and practical project experience.",
    "skills": "Students should add programming languages, technical tools and relevant soft skills to their profiles.",
    "projects": "Students can showcase academic and personal projects in their placement profiles.",
    "support": "For placement-related issues or unavailable information, students should contact their college placement cell."
}


# ChromaDB persistent storage
client = chromadb.PersistentClient(path="data/chroma")

faq = client.get_or_create_collection(
    name="campusbridge_faq"
)

faq.upsert(
    ids=list(FAQS.keys()),
    documents=list(FAQS.values())
)


# Tool 1: Get feature information
@tool
def get_feature_info(feature: str) -> str:
    """Get information about CampusBridge features.

    Args:
        feature: Feature name, e.g. profile, jobs, applications,
                 college, companies or eligibility.
    """
    info = FEATURES.get(feature.lower().strip())

    if info is None:
        return (
            f"'{feature}' is not available. "
            f"We have: {', '.join(FEATURES)}."
        )

    return info


# Tool 2: Get profile checklist
@tool
def get_profile_checklist() -> str:
    """Get a checklist of information students should prepare for their placement profile."""
    return (
        "Prepare your personal details, academic information, "
        "technical skills, projects, certifications, resume "
        "and achievements for your placement profile."
    )


# Tool 3: Search FAQs using ChromaDB
@tool
def search_faq(question: str) -> str:
    """Search CampusBridge FAQs about profiles, jobs, applications,
    eligibility, resumes, interviews, projects and placement support.

    Args:
        question: Student's question about CampusBridge.
    """
    results = faq.query(
        query_texts=[question],
        n_results=3
    )

    documents = results["documents"][0]

    return "\n".join(documents) if documents else (
        "No relevant information found. Please contact your college placement cell."
    )