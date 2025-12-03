import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_classic.chains.conversation.memory import ConversationSummaryMemory

# --- ESSENTIAL IMPORTS FOR CONVERSATIONAL FLOW ---
# These are necessary to integrate the memory object into the chain efficiently
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import HumanMessage, AIMessage, get_buffer_string
# --- NEW REQUIRED IMPORT: ChatMessageHistory is needed as the underlying store ---
# FIX: Changed the imported class to InMemoryChatMessageHistory to resolve the ImportError
from langchain_core.chat_history import InMemoryChatMessageHistory
# --------------------------------------------------------------------------------

from dotenv import load_dotenv
load_dotenv()

st.set_page_config(layout="wide")
st.title("🧠 RAG Q&A with Groq + Chroma + Memory")
st.markdown("---")

# --- Configuration ---
# Use a simple session ID for the single-user Streamlit app
SESSION_ID = "rag_session"
# Ensure the PDF file exists
PDF_PATH = "how to write ml paper.pdf"

# Initialize LLM, Embeddings, and Vectorstore outside functions 
# so they are only loaded once (Streamlit caching behavior)

@st.cache_resource
def setup_llm():
    """Initializes and returns the Groq LLM."""
    return ChatGroq(
        model="moonshotai/kimi-k2-instruct-0905",
        temperature=0.6,
    )

@st.cache_resource
def load_and_process_data():
    """Loads PDF, splits documents, creates embeddings, and initializes Chroma/Retriever."""
    try:
        if not os.path.exists(PDF_PATH):
            # Adjusted return to match the two expected return values (None, None) from the signature
            st.error(f"Error: PDF file not found at '{PDF_PATH}'. Please place the file in the same directory.")
            return None
            
        st.info(f"Loading and processing {PDF_PATH}...")
        loader = PyPDFLoader(PDF_PATH)
        data = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = text_splitter.split_documents(data)

        # Create embeddings and vectorstore
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
        retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
        st.success("Documents loaded and vector store ready!")
        
        return retriever
    except Exception as e:
        st.error(f"An error occurred during data processing: {e}")
        return None

# --- Setup LLM and Data ---
llm = setup_llm()
retriever = load_and_process_data()

if retriever is None:
    st.stop()

# --- Memory and Chain Setup ---

# 1. Define the Session History Store
@st.cache_resource
def get_session_history_store(llm_instance):
    """
    Initializes and returns a session-based storage for message history.
    
    CRITICAL FIX: We must return a ChatMessageHistory object, which implements 
    BaseChatMessageHistory and satisfies the RunnableWithMessageHistory interface.
    """
    # Use st.session_state to persist the memory object across reruns
    if "chat_memory_store" not in st.session_state:
        st.session_state.chat_memory_store = {}

    # Changed type hint to InMemoryChatMessageHistory for compatibility
    def get_history(session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in st.session_state.chat_memory_store:
            # Create a new instance of InMemoryChatMessageHistory for the session
            # This object is compatible with RunnableWithMessageHistory
            st.session_state.chat_memory_store[session_id] = InMemoryChatMessageHistory()
        
        # Note: ConversationSummaryMemory (imported above) is now unused, 
        # as ChatMessageHistory is the required underlying store.
        return st.session_state.chat_memory_store[session_id]
        
    return get_history

get_history = get_session_history_store(llm)

# 2. Updated Prompt Template to include Chat History
# RunnableWithMessageHistory handles converting the list of messages 
# from the ChatMessageHistory into a string and passes it via the 
# 'chat_history' key defined below.
system_prompt_template = """
You are a professional assistant specializing in the document provided. 
Always produce well-structured, clear, and readable output. 
Follow these instructions for every response:
1. Use headings for each section.
2. Use bullet points for lists.
3. Keep each section concise (3-5 sentences).
4. If you do not know the answer, say 'I don’t know' instead of guessing.
5. Adapt the structure based on the question type.

**CONVERSATION HISTORY:**
{chat_history}

**CONTEXT:**
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt_template),
    ("user", "{input}")
])

# 3. Document Chain and Retrieval Chain
document_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, document_chain)

# 4. Wrap with RunnableWithMessageHistory for full memory integration
# This chain automatically manages the 'chat_history' input key.
conversational_rag_chain = RunnableWithMessageHistory(
    retrieval_chain,
    get_history,
    input_messages_key="input",
    history_messages_key="chat_history", 
)

# --- Streamlit Chat UI ---

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Display chat messages ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- User input ---
query = st.chat_input("Ask me anything about the document:")

if query:
    # Add user message to session state
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and retrieving context..."):
            
            # --- Invoke the History-Aware Chain ---
            # Pass the query and the required config (session_id)
            config = {"configurable": {"session_id": SESSION_ID}}
            
            # The conversational_rag_chain handles fetching chat_history 
            # and updating the memory automatically after the call.
            response = conversational_rag_chain.invoke(
                {"input": query},
                config=config
            )
            answer = response["answer"]
            
            st.markdown(answer)

            # Add assistant response to session state
            st.session_state.messages.append({"role": "assistant", "content": answer})