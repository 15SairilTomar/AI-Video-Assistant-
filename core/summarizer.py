import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

def get_llm():
    model = ChatGroq(model = "openai/gpt-oss-20b", api_key = os.getenv("GROQ_API_KEY"), temperature=0.5)

    return model
def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
    return splitter.split_text(transcript)

def summarize(transcript: str) -> str:
    llm = get_llm()
    map_prompt = ChatPromptTemplate.from_messages([
        ("system", """
    You are an expert transcription summarizer.
    Summarize the provided transcript chunk while:
    - Preserving all important information and key concepts.
    - Retaining technical terms, examples, and explanations.
    - Removing unnecessary repetition and filler words.
    - Avoiding assumptions or information not present in the transcript.
    Keep the summary concise but informative.
"""),
        ("human", "{text}")
    ])

    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)
    chunk_summaries = [map_chain.invoke({"text" : chunk}) for chunk in chunks]

    combined = "\n\n".join(chunk_summaries)

    combined_prompt = ChatPromptTemplate.from_messages([
        ("system", """
    You are an expert AI summarizer.
    Combine the provided partial summaries into one coherent and
    well-structured summary.

    Requirements:
    - Organize information into logical bullet points.
    - Remove repeated information.
    - Preserve important concepts, explanations, and examples.
    - Maintain the original meaning.
    - Ensure the summary is concise, professional, and easy to understand.
    - Do not introduce information that is not present in the input.
"""),
        ("human", "{text}")
    ])
    combined_chain = combined_prompt | llm | StrOutputParser()

    return combined_chain.invoke({"text": combined})

def generate_title(transcript : str) -> str:
    llm = get_llm()

    title_chain = (
        RunnablePassthrough() | RunnableLambda(lambda x:{"text" : x}) | 
        ChatPromptTemplate.from_messages([
            (
                "system", 
                    "You are an expert video title generator. "
    "Generate a clear, meaningful, and relevant title "
    "that captures the main topic of the provided transcript. "
    "Maximum 8 words. Return only the title, without explanations or quotation marks."),
            ("human", "{text}"),
        ])| llm | StrOutputParser()
    )
    return title_chain.invoke(transcript[:1000])