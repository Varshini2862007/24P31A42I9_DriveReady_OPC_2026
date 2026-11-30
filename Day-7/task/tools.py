import csv, os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()                                   # reads GROQ_API_KEY from .env
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2, max_retries=3)

DATA = "data/student_queries.csv"

def save_query(query: dict, path: str = DATA) -> None:
    """Append one student query to the queries file."""
    os.makedirs("data", exist_ok=True)
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["name", "category", "question"]
        )
        if is_new:
            writer.writeheader()
        writer.writerow(query)