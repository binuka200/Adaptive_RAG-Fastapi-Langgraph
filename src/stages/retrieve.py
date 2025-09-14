from .base import BaseStage, GraphState


class RetrieveStage(BaseStage):
    def __init__(self):
        pass

    def retrieve(self, state: GraphState):
        """
        Retrieve documents from vectorstore

        Args:
            state (dict): The current graph state

        Returns:
            state (dict): New key added to state, documents, that contains retrieved documents
        """
        print("---RETRIEVE---")
        question = state["question"]

        # Write retrieved documents to documents key in state
        documents = self.retriever.invoke(question)
        return {"documents": documents}
