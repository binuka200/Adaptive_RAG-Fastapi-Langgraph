from langgraph.graph import StateGraph
from langgraph.graph import END
from stages.web_search import WebSearchStage
from stages.retrieve import RetrieveStage
from stages.grade import GradeStage
from stages.generate import GenerateStage
from stages.route import RouteStage
from stages.hallucination import HallucinationStage
from typing import List, Annotated
from typing_extensions import TypedDict
import operator


class GraphState(TypedDict):
    """
    Graph state is a dictionary that contains information we want to propagate to, and modify in, each graph node.
    """
    question: str  # User question
    generation: str  # LLM generation
    web_search: str  # Binary decision to run web search
    max_retries: int  # Max number of retries for answer generation
    answers: int  # Number of answers generated
    loop_step: Annotated[int, operator.add]
    documents: List[str]  # List of retrieved documents


workflow = StateGraph(GraphState)

# Define the nodes
workflow.add_node("websearch", WebSearchStage().web_search)  # web search
workflow.add_node("retrieve", RetrieveStage().retrieve)  # retrieve
# grade documents
workflow.add_node("grade_documents", GradeStage().grade_documents)
workflow.add_node("generate", GenerateStage().generate)  # generatae

# Build graph
workflow.set_conditional_entry_point(
    RouteStage().route_question,
    {
        "websearch": "websearch",
        "vectorstore": "retrieve",
    },
)
workflow.add_edge("websearch", "generate")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    GenerateStage().decide_to_generate,
    {
        "websearch": "websearch",
        "generate": "generate",
    },
)
workflow.add_conditional_edges(
    "generate",
    HallucinationStage().grade_generation_v_documents_and_question,
    {
        "not supported": "generate",
        "useful": END,
        "not useful": "websearch",
        "max retries": END,
    },
)

# Compile
graph = workflow.compile()
