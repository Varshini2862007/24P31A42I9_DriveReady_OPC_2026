import logging
import uuid
from langgraph.types import Command
from langgraph.errors import GraphRecursionError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler("team.log"),
        logging.StreamHandler()
    ]
)

from team import graph

print(
    "Welcome to CampusBridge AI Assistant!\n"
    "Type a student message, or start with 'College:' for college requests. "
    "'quit' to stop."
)

while True:
    msg = input("\n> ").strip()

    if msg.lower() == "quit":
        break

    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "recursion_limit": 15
    }

    try:
        result = graph.invoke(
            {"message": msg, "done": []},
            config
        )

        if "__interrupt__" in result:
            q = result["__interrupt__"][0].value["query"]

            print(
                f"COLLEGE, approve? "
                f"{q['name']} · {q['category']} · {q['question']}"
            )

            result = graph.invoke(
                Command(resume=input("yes / no: ")),
                config
            )

        print("Bot:", result["reply"])

    except GraphRecursionError:
        print(
            "Bot: Sorry, that took longer than expected. "
            "The college placement cell will assist you."
        )

    except Exception as e:
        logging.getLogger("team").exception("error")
        print("Bot: Sorry, something went wrong. Please try again.")