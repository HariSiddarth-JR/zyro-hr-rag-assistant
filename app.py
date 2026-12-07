import os
import streamlit as st
from groq import Groq
import groq
import langchain_groq
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

#-------------------------
#CONFIG
#-------------------------

st.set_page_config(
    page_title="Zyro HR Assistant",
    page_icon="🤖"
)
st.write("Groq SDK:", groq.__version__)
st.write("LangChain Groq:", langchain_groq.__version__)

LLM_MODEL = "openai/gpt-oss-120b"

st.write("DEPLOYMENT VERSION: GPT-OSS-120B-TEST")
st.write("ACTIVE MODEL:", LLM_MODEL)

#Put your Groq API Key in Streamlit Secrets
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
os.environ["GROQ_API_KEY"] = GROQ_API_KEY

st.write("Key loaded:", bool(GROQ_API_KEY))
st.write("Key length:", len(GROQ_API_KEY.strip()))
st.write("Key starts correctly:", GROQ_API_KEY.strip().startswith("gsk_"))
#"""-------------------------
#LOAD RAG COMPONENTS
#-------------------------"""

@st.cache_resource
def build_rag():

    loader = PyPDFDirectoryLoader("zyro-dynamics-hr-corpus")
    documents = loader.load()

    if not documents:
        raise ValueError("No PDF documents found in the HR corpus folder.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text could be extracted from the PDFs.")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(
        chunks,
        embeddings
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 8}
    )

    llm = ChatGroq(
        model_name="openai/gpt-oss-120b",
        groq_api_key=GROQ_API_KEY.strip(),
        temperature=0.1,
        max_tokens=1024
    )

    return retriever, llm

retriever, llm = build_rag()

st.write("MODEL NAME:", llm.model_name)
st.write("INVOCATION MODEL:", llm._get_invocation_params().get("model"))
st.write("ACTUAL MODEL:", llm.model_name)

if st.button("Test ChatGroq"):
    try:
        response = llm.invoke("Reply with: Hello")
        st.success(response.content)
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")
#"""-------------------------
#PROMPT
#-------------------------"""

RAG_PROMPT = ChatPromptTemplate.from_template(
'''
You are an HR assistant for Zyro Dynamics.

Answer using ONLY the provided context.

Provide a complete answer and include all relevant policy details found in the context.

If multiple requirements exist, summarize them as bullet points.

If the answer is not present, respond:
"Information not found in HR policies."

Context:
{context}

Question:
{question}

Answer:
'''
)

#"""-------------------------
#HELPERS
#-------------------------"""

def format_docs(docs):
    return "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
        f"Page: {doc.metadata.get('page', 'Unknown')}\n"
        f"Content: {doc.page_content}"
        for doc in docs
    )

def rag_chain(question):

    docs = retriever.invoke(question)

    context = format_docs(docs)

    chain = (
        RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    return chain.invoke({
        "context": context,
        "question": question
    })

REFUSAL_MESSAGE = (
"I can only answer questions related to Zyro Dynamics HR policies."
)

def ask_bot(question):

    hr_keywords = [
        "leave",
        "employee",
        "policy",
        "salary",
        "benefits",
        "work from home",
        "performance",
        "security",
        "travel",
        "expense",
        "onboarding",
        "separation",
        "conduct",
        "posh",
        "hr"
    ]

    if not any(k in question.lower() for k in hr_keywords):
        return REFUSAL_MESSAGE

    return rag_chain(question)
#"""-------------------------
#UI
#-------------------------"""

st.title("🤖 Zyro Dynamics HR Assistant")

if st.button("Test Groq API"):
    try:
        client = Groq(api_key=GROQ_API_KEY.strip())

        result = client.models.list()

        st.success("Groq authentication successful!")
        st.write("Available models:", len(result.data))

    except Exception as e:
        st.error(f"Groq test failed: {type(e).__name__}")
        st.write(str(e))

question = st.text_input(
    "Ask a question about HR policies"
)

if st.button("Submit"):

    if question.strip():

        with st.spinner("Searching policies..."):
            answer = ask_bot(question)

        st.markdown("### Answer")
        st.write(answer)
    else:
        st.warning("Please enter a question.")

