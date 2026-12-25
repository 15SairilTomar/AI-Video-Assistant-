import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE = 8000
CHUNK_OVERLAP = 500


def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,
        max_retries=6,  
    )


def build_chain(system_prompt):
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{text}")]
    )
    return prompt | get_llm() | StrOutputParser()


def make_batches(texts: list) -> list:
    """Group partial results so that each reduce request stays small."""
    batches, current, size = [], [], 0
    for text in texts:
     
        if len(current) >= 2 and size + len(text) > CHUNK_SIZE:
            batches.append(current)
            current, size = [], 0
        current.append(text)
        size += len(text)
    batches.append(current)
    return batches


def map_reduce(transcript: str, task: str) -> str:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_text(transcript) or [transcript]

    
    map_chain = build_chain(task)
    results = [map_chain.invoke({"text": chunk}) for chunk in chunks]

    reduce_chain = build_chain(
        "You are given partial lists extracted from consecutive parts of one "
        "transcript. Merge them into one list, following these instructions:\n"
        + task
        + "\nRemove duplicates. Ignore 'none identified' notes unless every "
        "list is empty. Do not invent information."
    )
    while len(results) > 1:
        results = [
            reduce_chain.invoke({"text": "\n\n".join(batch)})
            for batch in make_batches(results)
        ]
    return results[0]


def extract_action_items(transcript: str) -> str:
    return map_reduce(transcript, """
You are a meeting assistant. Extract all action items from the transcript.
For each, give the task, the assigned person and the deadline
(use "Not specified" for missing details).
Include only actual tasks or agreed actions. Do not invent information.
If there are none, return "No action items identified."
""")


def extract_key_decisions(transcript: str) -> str:
    return map_reduce(transcript, """
You are a meeting assistant. Extract all key decisions from the transcript.
Include only decisions that were finalized or agreed upon, not suggestions
or unresolved discussions. Do not invent information.
If there are none, return "No key decisions identified."
""")


def extract_questions(transcript: str) -> str:
    return map_reduce(transcript, """
You are a meeting assistant. Extract the important questions raised in the
transcript, both answered and unanswered. Do not invent questions.
If there are none, return "No questions identified."
""")