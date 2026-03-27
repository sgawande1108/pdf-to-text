import os
import numpy as np
import torch
import gradio as gr
from langchain_community.llms import HuggingFacePipeline
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.text_splitter import CharacterTextSplitter

# Enable LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
# Note: Set your LANGCHAIN_API_KEY environment variable or uncomment and add it here
# os.environ["LANGCHAIN_API_KEY"] = "your_api_key_here"

if "LANGCHAIN_API_KEY" not in os.environ:
    print("Warning: LANGCHAIN_API_KEY not set. LangSmith tracing will not work. Please set it in your environment or in the code.")

# ==============================
# STEP 1: Load Text File
# ==============================

with open("output.txt", "r", encoding="utf-8") as f:
    text = f.read()

# ==============================
# STEP 2: Text Splitting
# ==============================

text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
docs = text_splitter.create_documents([text])

# ==============================
# STEP 3: Create Embeddings and Vector Store
# ==============================

embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(docs, embeddings)

# ==============================
# STEP 4: Load Local LLM
# ==============================

llm = HuggingFacePipeline.from_model_id(
    model_id="google/flan-t5-small",
    task="text2text-generation",
    device=0 if torch.cuda.is_available() else -1,
    model_kwargs={"temperature": 0, "max_length": 256}
)

# ==============================
# STEP 5: Create RAG Chain
# ==============================

qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever())

# ==============================
# STEP 6: RAG Function
# ==============================

def answer_question(query):
    return qa_chain.run(query)

# ==============================
# STEP 7: Gradio UI
# ==============================

interface = gr.Interface(
    fn=answer_question,
    inputs=gr.Textbox(label="Ask a Question"),
    outputs=gr.Textbox(label="Answer"),
    title="Local RAG Pipeline (PDF Based) with LangSmith Tracing",
    description="Ask questions from your extracted PDF text. Traces are sent to LangSmith."
)

interface.launch()