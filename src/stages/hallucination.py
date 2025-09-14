from query.grade import GradeHallucinations, GradeAnswer
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from .base import BaseStage

load_dotenv()


class HallucinationStage(BaseStage):
    def __init__(self):
        self.hallucination_grader_instructions = """You are a teacher grading a quiz. 

        You will be given FACTS and a STUDENT ANSWER. 

        Here is the grade criteria to follow:

        (1) Ensure the STUDENT ANSWER is grounded in the FACTS. 

        (2) Ensure the STUDENT ANSWER does not contain "hallucinated" information outside the scope of the FACTS.

        Score:

        A score of "yes" means that the student's answer meets all of the criteria. This is the highest (best) score. 

        A score of "no" means that the student's answer does not meet all of the criteria. This is the lowest possible score you can give.

        For the explanation field, provide a simple, clear string explanation of your reasoning. Do not use complex nested structures or dictionaries. Just provide a straightforward text explanation.

        Avoid simply stating the correct answer at the outset."""
        self.structured_llm_hallucination_grader = self.llm.with_structured_output(
            GradeHallucinations)

        self.hallucination_grader_prompt = "FACTS: \n\n {documents} \n\n STUDENT ANSWER: {generation}"

        self.answer_grader_instructions = """You are a teacher grading a quiz. 

        You will be given a QUESTION and a STUDENT ANSWER. 

        Here is the grade criteria to follow:

        (1) Ensure the STUDENT ANSWER is concise and relevant to the QUESTION

        (2) Ensure the STUDENT ANSWER helps to answer the QUESTION

        Score:

        A score of "yes" means that the student's answer meets all of the criteria. This is the highest (best) score. 

        A score of "no" means that the student's answer does not meet all of the criteria. This is the lowest possible score you can give.

        For the explanation field, provide a simple, clear string explanation of your reasoning. Do not use complex nested structures or dictionaries. Just provide a straightforward text explanation.

        Avoid simply stating the correct answer at the outset."""
        self.structured_llm_answer_grader = self.llm.with_structured_output(
            GradeAnswer)
        self.answer_grader_prompt = "QUESTION: \n\n {question} \n\n STUDENT ANSWER: {generation}"

    def grade_generation_v_documents_and_question(self, state):
        """
        Determines whether the generation is grounded in the document and answers question

        Args:
            state (dict): The current graph state

        Returns:
            str: Decision for next node to call
        """

        print("---CHECK HALLUCINATIONS---")
        question = state["question"]
        documents = state["documents"]
        generation = state["generation"]
        # Default to 3 if not provided
        max_retries = state.get("max_retries", 3)

        hallucination_grader_prompt_formatted = self.hallucination_grader_prompt.format(
            documents=self.format_docs(documents), generation=generation.content)
        score = self.structured_llm_hallucination_grader.invoke([SystemMessage(
            content=self.hallucination_grader_instructions)] + [HumanMessage(content=hallucination_grader_prompt_formatted)])
        grade = score.binary_score

        # Check hallucination
        if grade == "yes":
            print("---DECISION: GENERATION IS GROUNDED IN DOCUMENTS---")
            # Check question-answering
            print("---GRADE GENERATION vs QUESTION---")
            # Test using question and generation from above
            answer_grader_prompt_formatted = self.answer_grader_prompt.format(
                question=question, generation=generation.content)
            score = self.structured_llm_answer_grader.invoke([SystemMessage(
                content=self.answer_grader_instructions)] + [HumanMessage(content=answer_grader_prompt_formatted)])
            grade = score.binary_score
            if grade == "yes":
                print("---DECISION: GENERATION ADDRESSES QUESTION---")
                return "useful"
            elif state["loop_step"] <= max_retries:
                print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION---")
                return "not useful"
            else:
                print("---DECISION: MAX RETRIES REACHED---")
                return "max retries"
        elif state["loop_step"] <= max_retries:
            print("---DECISION: GENERATION IS NOT GROUNDED IN DOCUMENTS, RE-TRY---")
            return "not supported"
        else:
            print("---DECISION: MAX RETRIES REACHED---")
            return "max retries"
