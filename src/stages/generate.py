
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from .base import BaseStage, GraphState

load_dotenv()


class GenerateStage(BaseStage):
    def __init__(self):
        self.rag_prompt = """You are an assistant for question-answering tasks. 

        Use the following pieces of retrieved context to answer the question. 

        If you don't know the answer, just say that you don't know. 

        Use three sentences maximum and keep the answer concise.

        Question: {question} 

        Context: {context} 

        Answer:"""

    def generate(self, state: GraphState):
        """
        Generate answer using RAG on retrieved documents

        Args:
            state (dict): The current graph state

        Returns:
            state (dict): New key added to state, generation, that contains LLM generation
        """
        print("---GENERATE---")
        question = state["question"]
        documents = state["documents"]
        loop_step = state.get("loop_step", 0)

        # RAG generation
        docs_txt = self.format_docs(documents)
        rag_prompt_formatted = self.rag_prompt.format(
            context=docs_txt, question=question)
        generation = self.llm.invoke(
            [HumanMessage(content=rag_prompt_formatted)])
        return {"generation": generation, "loop_step": loop_step+1}

    def decide_to_generate(self, state: GraphState):
        """
        Determines whether to generate an answer, or add web search

        Args:
            state (dict): The current graph state

        Returns:
            str: Binary decision for next node to call
        """

        print("---ASSESS GRADED DOCUMENTS---")
        web_search = state["web_search"]

        if web_search == "Yes":
            # All documents have been filtered check_relevance
            # We will re-generate a new query
            print(
                "---DECISION: NOT ALL DOCUMENTS ARE RELEVANT TO QUESTION, INCLUDE WEB SEARCH---")
            return "websearch"
        else:
            # We have relevant documents, so generate answer
            print("---DECISION: GENERATE---")
            return "generate"
