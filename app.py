import os
from dotenv import load_dotenv

import streamlit as st

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Check API key
if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY not found in .env file"
    )

# ==========================================
# CONFIGURATION
# ==========================================

CHROMA_PATH = "chroma_db"

# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ==========================================
# LOAD VECTOR DATABASE
# ==========================================

db = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings
)

# ==========================================
# LOAD GEMINI MODEL
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3
)

# ==========================================
# PROMPT TEMPLATE
# ==========================================

PROMPT_TEMPLATE = """
You are RAGCHAT, a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not found in the context, reply exactly:

"I could not find that information in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:
"""

# ==========================================
# STREAMLIT PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="RAGCHAT",
    page_icon="🤖",
    layout="wide"
)

# ==========================================
# HEADER
# ==========================================

st.title("🤖 RAGCHAT")
st.markdown(
    "### AI-Powered Retrieval Augmented Generation Chatbot"
)

st.divider()

# ==========================================
# SESSION STATE FOR CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# DISPLAY OLD MESSAGES
# ==========================================

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ==========================================
# USER INPUT
# ==========================================

user_question = st.chat_input(
    "Ask RAGCHAT something about your documents..."
)

if user_question:

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_question)

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    # Assistant response
    with st.chat_message("assistant"):

        with st.spinner("RAGCHAT is thinking..."):

            # Retrieve similar chunks
            results = db.similarity_search(
                user_question,
                k=5
            )

            # Combine retrieved chunks
            context = "\n\n".join(
                [doc.page_content for doc in results]
            )

            # Create prompt
            prompt = ChatPromptTemplate.from_template(
                PROMPT_TEMPLATE
            )

            chain = prompt | llm

            # Generate answer
            response = chain.invoke(
                {
                    "context": context,
                    "question": user_question
                }
            )

            answer = response.content

            st.markdown(answer)

            # Save assistant message
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

            # Optional context viewer
            with st.expander(
                "📄 Retrieved Context"
            ):
                st.write(context)

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Powered by Gemini • LangChain • ChromaDB • Streamlit"
)