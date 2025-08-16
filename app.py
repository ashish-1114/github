import os
import gradio as gr
from langchain_community.llms import Ollama
from langchain.chains import ConversationalRetrievalChain
from langchain.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from duckduckgo_search import DDGS

# ========== SETUP ==========

DATA_PATH = "data"
DB_PATH = "embeddings"

# Initialize Ollama LLM (make sure Ollama is installed and a model is pulled, e.g. llama2)
llm = Ollama(model="llama2")

# Embeddings
embeddings = OllamaEmbeddings(model="llama2")

# Load documents (PDF + TXT)
docs = []
for file in os.listdir(DATA_PATH):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(DATA_PATH, file))
        docs.extend(loader.load())
    elif file.endswith(".txt"):
        loader = TextLoader(os.path.join(DATA_PATH, file))
        docs.extend(loader.load())

# Split docs into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
documents = splitter.split_documents(docs)

# Create/Load Vector DB
vectordb = Chroma.from_documents(documents, embeddings, persist_directory=DB_PATH)
vectordb.persist()

# Conversational Retrieval Chain
qa_chain = ConversationalRetrievalChain.from_llm(llm, vectordb.as_retriever())

chat_history = []


# ========== ONLINE SEARCH ==========

def online_search(query):
    with DDGS() as ddg:
        results = ddg.text(query, max_results=3)
    return "\n".join([f"- {r['title']}: {r['href']}" for r in results])


# ========== CHAT FUNCTION ==========

def chat(query):
    global chat_history

    # First check local DB
    result = qa_chain({"question": query, "chat_history": chat_history})
    answer = result["answer"]

    # If weak/confused answer, try online search
    if "I don't know" in answer or len(answer) < 50:
        web_results = online_search(query)
        if web_results:
            answer += "\n\n🌐 I found this online:\n" + web_results

    # Update history
    chat_history.append((query, answer))
    return answer


# ========== GRADIO UI ==========

with gr.Blocks() as demo:
    gr.Markdown("# 🤖 Local + Online Chatbot")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Type your question here...")

    def respond(message, chat_history):
        answer = chat(message)
        chat_history.append((message, answer))
        return "", chat_history

    msg.submit(respond, [msg, chatbot], [msg, chatbot])

demo.launch()
