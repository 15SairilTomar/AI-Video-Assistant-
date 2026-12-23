from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from core.vectorstore import build_vector_store, load_vector_store, get_retriever
import os
def get_llm():
    return ChatGroq(
            model="openai/gpt-oss-20b",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0.2
        )

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def build_rag_chain(transcript: str):
    vector_store = build_vector_store(transcript)

    retriever = get_retriever(vector_store, k=4)
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [("system", """
        You are an AI assistant. Answer the user's question
using only the provided context.

If the answer is not available in the context,
say that you couldn't find the information.
Do not invent information.

Context:
{context}


"""), ("human", "{question}")]
    )
    rag_chain = ({"context" : retriever | RunnableLambda(format_docs),
                  "question" : RunnablePassthrough()} | prompt | llm | StrOutputParser()
    )

    return rag_chain

def load_rag_chain():
    vector_store = load_vector_store()
    retriever = get_retriever(vector_store, k =4)
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([("system", """
You are an AI assistant. Answer the user's question
using only the provided context.

If the answer is not available in the context,
say that you couldn't find the information.
Do not invent information.

Context:
{context}"""),
("human", "{question}")
    ])
    rag_chain = (
        {"context" : retriever | RunnableLambda(format_docs) , "question" : RunnablePassthrough()
        }| prompt | llm | StrOutputParser())
    return rag_chain

def ask_question(rag_chain, question: str) -> str:
 
    answer = rag_chain.invoke(question)
   
    return answer    