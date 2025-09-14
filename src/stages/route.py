from query.route import RouteQuery
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from .base import BaseStage, GraphState

load_dotenv()


class RouteStage(BaseStage):
    def __init__(self):
        self.router_instructions = """You are an expert at routing a user question to a vectorstore or web search.

The vectorstore contains documents from uploaded files in the uploads directory, including PDFs, Word documents, PowerPoint presentations, text files, HTML files, Excel spreadsheets, and other supported formats.
                                    
Use the vectorstore for questions related to the content of the uploaded documents. For all else, use web-search."""
        self.structured_llm_router = self.llm.with_structured_output(
            RouteQuery)

    def route_question(self, state: GraphState):
        """
        Route question to web search or RAG 

        Args:
            state (dict): The current graph state

        Returns:
            str: Next node to call
        """

        print("---ROUTE QUESTION---")
        source = self.structured_llm_router.invoke([SystemMessage(
            content=self.router_instructions)] + [HumanMessage(content=state["question"])])
        if source.datasource == 'websearch':
            print("---ROUTE QUESTION TO WEB SEARCH---")
            return "websearch"
        elif source.datasource == 'vectorstore':
            print("---ROUTE QUESTION TO RAG---")
            return "vectorstore"
