#
from typing import Any, Dict
from graph.chains.retrieval_grader import retrieval_grader
from graph.state import GraphState

def grade_documents(state: GraphState) -> Dict[str, Any]:
    print("Checking the relevance of the document...")
    question = state["question"]
    documents = state["documents"]
    filtered_docs = []
    web_search = False
    for doc in documents:
        score = retrieval_grader.invoke(
            {"question": question, "document": doc.page_content}
        )
        grade = score.binary_score
        if grade.lower() == "yes":
            print("Grade: document relevant")
            filtered_docs.append(doc)
        else:
            print("Grade: document not relevant")
            web_search = True
            continue
    return {"documents": filtered_docs, "question": question, "web_search": web_search}