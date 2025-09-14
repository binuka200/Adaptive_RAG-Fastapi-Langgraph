from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from langchain_community.tools import TavilySearchResults
from ingester import Ingester
from typing import List, Annotated
from typing_extensions import TypedDict
import operator

load_dotenv()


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


class BaseStage:
    llm = ChatMistralAI(model="mistral-large-latest", temperature=0)
    web_search_tool = TavilySearchResults(k=3)
    ingester = Ingester()
    vectorstore = ingester.vectorstore
    retriever = vectorstore.as_retriever()

    def __init__(self):
        pass

    def format_docs(self, docs):
        return "\n\n".join(doc.page_content for doc in docs)
