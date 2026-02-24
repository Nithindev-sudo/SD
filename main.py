import streamlit as st
import os
import httpx
import tiktoken
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import tempfile
from pdfminer.high_level import extract_text
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings





tiktoken_cache_dir = "./token"
os.environ["TIKTOKEN_CACHE_DIR"] = tiktoken_cache_dir
client = httpx.Client(verify=False)


# Page configuration
st.set_page_config(page_title="RAG PDF Summarizer")

# App title
st.title("RAG-powered PDF Summarizer")

st.write("Step 1: Streamlit app is running successfully ✅")

llm = ChatOpenAI(
    base_url="https://api.groq.com/openai/v1",
    model="llama-3.1-8b-instant",
    api_key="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",
    http_client=client
)

# embedding_model = OpenAIEmbeddings(
#     base_url="https://api.openai.com/v1",
#     model="text-embedding-3-large",
#     api_key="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",
#     http_client=client
# )

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

st.write("Step 2 (Groq + HF): LLM and Embeddings setup completed ✅")

# PDF uploader
uploaded_file = st.file_uploader(
    "Upload a PDF file",
    type=["pdf"]
)

if uploaded_file:
    st.success("PDF uploaded successfully 📄")

    # Save uploaded PDF to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(uploaded_file.read())
        temp_pdf_path = temp_file.name

    st.write("Temporary PDF path:")
    st.code(temp_pdf_path)

    # Extract text from PDF
    raw_text = extract_text(temp_pdf_path)

    st.success("Text extracted from PDF ✅")

    # Show basic stats
    st.write("Total characters extracted:")
    st.code(len(raw_text))

    # Show a preview (first 500 characters)
    st.write("Text preview:")
    st.text(raw_text[:500])

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(raw_text)
    st.success("Text chunking completed ✅")
    st.write("Number of chunks:")
    st.code(len(chunks))

    # Preview first chunk
    st.write("First chunk preview:")
    st.text(chunks[0][:500])

    with st.spinner("Creating vector database & indexing document..."):
        vectordb = Chroma.from_texts(
            texts=chunks,
            embedding=embedding_model,
            persist_directory="./chroma_index"
        )

        vectordb.persist()
    st.success("Vector database created and stored successfully ✅")
    retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    with st.spinner("Running RAG summarization..."):
        docs = retriever.invoke(
            "Summarize the document based on the key topics."
        )

        context = "\n\n".join(doc.page_content for doc in docs)

        prompt = f"""
You are an assistant summarizing a document.
Use ONLY the provided context.

Context:
{context}

Task:
Summarize the document based on the key topics.
"""

        response = llm.invoke(prompt)

    st.subheader("📄 Document Summary")
    st.write(response.content)

    with st.expander("📚 Source Chunks Used"):
        for i, doc in enumerate(docs):
            st.markdown(f"**Chunk {i+1}**")
            st.write(doc.page_content[:500])