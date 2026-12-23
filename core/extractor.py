from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import os
def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2
    )


def build_chain(system_prompt):
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{text}")
    ])

    return prompt | llm | StrOutputParser()

def extract_action_items(transcript: str) -> str:

    system_prompt = """
    You are a meeting assistant. Extract all action items from
    the given transcript.
    For each action item, provide:
    1. Task description
    2. Assigned person (if mentioned)
    3. Deadline (if mentioned)

    Instructions:
    - Extract only actual tasks or agreed actions.
    - Do not invent information.
    - Avoid duplicates.
    - Use "Not specified" for missing details.
    - If no action items exist, return "No action items identified."
    Keep the output clear and concise.
    """

    chain = build_chain(system_prompt)
    return chain.invoke({"text": transcript})


def extract_key_decisions(transcript: str) -> str:

    system_prompt = """
    You are a meeting assistant. Extract all key decisions from
    the given transcript.

    Instructions:
    - Identify decisions that were finalized or agreed upon.
    - Include important decisions about plans, strategies or tasks.
    - Do not include suggestions or unresolved discussions.
    - Do not invent information.
    - Avoid duplicates.
    - If no key decisions exist, return "No key decisions identified."
    Keep the output clear and concise.
    """

    chain = build_chain(system_prompt)
    return chain.invoke({"text": transcript})

def extract_questions(transcript: str) -> str:
    system_prompt = """
 You are a meeting assistant. Extract all important questions
    raised during the given transcript.

    Instructions:
    - Extract questions asked by participants.
    - Include unanswered and answered questions.
    - Avoid duplicates.
    - Do not invent questions.
    - If no questions exist, return "No questions identified."

    Keep the output clear and concise."""
    chain = build_chain(system_prompt)
    return chain.invoke(transcript)