from query.grade import GradeDocuments
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from .base import BaseStage, GraphState

load_dotenv()


class GradeStage(BaseStage):
    def __init__(self):
        self.doc_grader_instructions = """You are a grader assessing relevance of a retrieved document to a user question.

        If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant.

        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
        self.structured_llm_doc_grader = self.llm.with_structured_output(
            GradeDocuments)

        self.doc_grader_prompt = "Here is the retrieved document: \n\n {document} \n\n Here is the user question: \n\n {question}"

    def grade_documents(self, state: GraphState):
        """
        Determines whether the retrieved documents are relevant to the question
        If any document is not relevant, we will set a flag to run web search

        Args:
            state (dict): The current graph state

        Returns:
            state (dict): Filtered out irrelevant documents and updated web_search state
        """

        print("---CHECK DOCUMENT RELEVANCE TO QUESTION---")
        question = state["question"]
        documents = state["documents"]

        # Score each doc
        filtered_docs = []
        web_search = "No"
        for d in documents:
            doc_grader_prompt_formatted = self.doc_grader_prompt.format(
                document=d.page_content, question=question)
            score = self.structured_llm_doc_grader.invoke([SystemMessage(
                content=self.doc_grader_instructions)] + [HumanMessage(content=doc_grader_prompt_formatted)])
            grade = score.binary_score
            # Document relevant
            if grade.lower() == "yes":
                print("---GRADE: DOCUMENT RELEVANT---")
                filtered_docs.append(d)
            # Document not relevant
            else:
                print("---GRADE: DOCUMENT NOT RELEVANT---")
                # We do not include the document in filtered_docs
                # We set a flag to indicate that we want to run web search
                web_search = "Yes"
                continue
        return {"documents": filtered_docs, "web_search": web_search}
