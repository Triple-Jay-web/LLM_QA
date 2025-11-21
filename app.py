# Student Information
# Matric Number: 22cd032123
# Name: Chima Joseph Kalu

import os
import re
import streamlit as st
from google import genai
from dotenv import load_dotenv

# Load environment variables (critical for local testing)
load_dotenv()

# --- Utility Functions ---

def refine_query(input_text: str) -> str:
    """Applies preprocessing: lowercasing, and removing special characters/punctuation."""
    if not input_text:
        return ""
    
    # 1. Convert to lowercase
    normalized_text = input_text.lower()
    
    # 2. Remove all non-alphanumeric and non-space characters (punctuation removal)
    cleaned_text = re.sub(r'[^\w\s]', '', normalized_text)
    
    # 3. Tokenization (by splitting) and re-joining
    tokens = cleaned_text.split()
    return " ".join(tokens)

@st.cache_resource
def initialize_llm_client():
    """Initializes the LLM client, caching it to avoid re-initialization on every rerun."""
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        st.error("LLM API Key not configured. Please set the GEMINI_API_KEY environment variable.")
        return None
    try:
        return genai.Client(api_key=gemini_key)
    except Exception as e:
        st.error(f"Failed to initialize LLM client: {e}")
        return None

def get_llm_answer(client: genai.Client, processed_query: str) -> str:
    """Handles the API call to the LLM."""
    
    system_guide = "You are a professional, accurate Question Answering system designed for academic contexts. Provide a clear and detailed answer."
    prompt = f"User Query: {processed_query}"
    
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config={'system_instruction': system_guide}
        )
        return response.text.strip()
    except Exception as e:
        return f"API Error: Could not get a response from the LLM. Details: {e}"

# --- Streamlit Application Layout ---

def streamlit_web_gui():
    """Builds and runs the Streamlit Web GUI application."""
    
    st.set_page_config(page_title="NLP Q&A System", layout="centered")
    
    st.title("📚 Project 2: NLP Question-and-Answering System")
    st.caption("Using Streamlit and the Gemini API")

    llm_client = initialize_llm_client()
    if llm_client is None:
        return

    # --- Input Component ---
    with st.form("qa_form"):
        user_question = st.text_input(
            "Enter your natural-language question:",
            placeholder="e.g., What is the capital of Nigeria and why?",
            key="user_input"
        )
        submitted = st.form_submit_button("Get LLM Answer 💡")

    if submitted and user_question:
        # 1. Process the question
        processed_question = refine_query(user_question)
        
        # Display placeholders while waiting for API response
        st.subheader("Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("### 1. Original Question")
            st.code(user_question, language="text")
        
        with col2:
            st.warning("### 2. Processed Question")
            st.code(processed_question, language="text")

        # 2. Get LLM response
        with st.spinner('Waiting for LLM response...'):
            llm_response = get_llm_answer(llm_client, processed_question)
        
        # 3. Display the generated answer
        st.success("### 3. LLM API Response")
        st.markdown(llm_response)

    elif submitted and not user_question:
        st.error("Please enter a question to proceed.")

if __name__ == "__main__":
    streamlit_web_gui()