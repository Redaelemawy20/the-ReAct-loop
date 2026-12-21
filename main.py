from dotenv import load_dotenv
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
load_dotenv()

subjects = [
    {"id": 1, "name": "Math"},
    {"id": 2, "name": "Physics"},
    {"id": 3, "name": "Chemistry"},
    {"id": 4, "name": "Biology"},
    {"id": 5, "name": "English"},
]

students_grades = [
    {"name": "Ahmed", "grades": {1: 88, 2: 75, 3: 92, 4: 81, 5: 70}},
    {"name": "Sara", "grades": {1: 95, 2: 89, 3: 84, 4: 90, 5: 93}},
    {"name": "Omar", "grades": {1: 62, 2: 70, 3: 58, 4: 66, 5: 74}},
    {"name": "Mona", "grades": {1: 78, 2: 82, 3: 88, 4: 94, 5: 85}},
    {"name": "Youssef", "grades": {1: 99, 2: 96, 3: 91, 4: 87, 5: 80}},
    {"name": "Nour", "grades": {1: 71, 2: 65, 3: 79, 4: 83, 5: 90}},
    {"name": "Karim", "grades": {1: 55, 2: 60, 3: 67, 4: 59, 5: 72}},
    {"name": "Laila", "grades": {1: 84, 2: 91, 3: 77, 4: 88, 5: 95}},
    {"name": "Hassan", "grades": {1: 90, 2: 85, 3: 93, 4: 76, 5: 68}},
    {"name": "Farah", "grades": {1: 73, 2: 78, 3: 81, 4: 92, 5: 87}},
]


@tool
def get_subject_by_id(subject_id: int):
    """Get a subject (id and name) by its id."""
    for subject in subjects:
        if subject["id"] == subject_id:
            return subject
    return None


@tool
def get_grades_by_student_name(name: str):
    """Get a student's grades by their name, as a dict of subject id to grade."""
    for student in students_grades:
        if student["name"].lower() == name.lower():
            return student["grades"]
    return None


def run_agent(question: str):
    tools=[get_subject_by_id, get_grades_by_student_name]
    llm = init_chat_model("ollama:qwen3:1.7b",temperature=0)
    llm = llm.bind_tools(tools=tools)

    tools_dict = {
        "get_subject_by_id": get_subject_by_id,
        "get_grades_by_student_name": get_grades_by_student_name,
    }
    system_prompt = """You are a school grades assistant. Answer only from tool results.

Rules:
- get_grades_by_student_name(name): use it to get a student's grades.
  Returns {subject_id: grade}, The keys are subject IDs, not names.
- get_subject_by_id(subject_id): use it to get a subject's name.

- If a tool returns None, say "not found"."""

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=question)]
    max_iteration = 10

    for iteration in range(1, max_iteration):
        print(f"--- iteration {iteration} ---")
        result = llm.invoke(input=messages)
        messages.append(result)

        if (len(result.tool_calls) <= 0):
            print(result.content)
            return result.content

        tool_call = result.tool_calls[0]
        print(f"calling {tool_call['name']} with {tool_call['args']}")
        tool = tools_dict.get(tool_call["name"])
        if tool is None:
            tool_result = f"Error: there is no tool called {tool_call['name']}."
        else:
            tool_result = tool.invoke(tool_call["args"])
        messages.append(
            ToolMessage(content=str(tool_result), tool_call_id=tool_call["id"])
        )


if __name__ == "__main__":
    run_agent("Which subject name did Nour got 83?")