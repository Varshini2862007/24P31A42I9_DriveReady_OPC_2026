import uuid
from langgraph.types import Command
from graph import graph

while True:
    msg = input("\nStudent (or 'quit'): ").strip()
    if msg.lower() == "quit":
        break

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one thread per query

    try:
        result = graph.invoke({"message": msg}, config)

        if "__interrupt__" in result:
            query = result["__interrupt__"][0].value["query"]
            print(f"COLLEGE, approve? {query['name']} · {query['category']} · {query['question']}")

            answer = input("yes / no: ")
            result = graph.invoke(Command(resume=answer), config)

        print("Bot:", result["reply"])

    except Exception as e:
        print("Bot: Sorry, I couldn't record your query. Please provide your name and question.")
        print("   (error:", e, ")")