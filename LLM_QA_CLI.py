# Student Information
# Matric Number: 22cd032123
# Name: Chima Joseph Kalu

import os
import re
import argparse
from google import genai
from dotenv import load_dotenv

# Load environment variables (like API key) from a .env file
load_dotenv()

def refine_query(input_text: str) -> str:
    """
    Applies preprocessing: lowercasing, and removing special characters/punctuation.
    This fulfills the preprocessing requirement for the CLI.
    """
    if not input_text:
        return ""
    
    # 1. Convert to lowercase
    normalized_text = input_text.lower()
    
    # 2. Remove all non-alphanumeric and non-space characters (punctuation removal)
    cleaned_text = re.sub(r'[^\w\s]', '', normalized_text)
    
    # 3. Tokenization (by splitting) and re-joining (to remove extra spaces)
    tokens = cleaned_text.split()
    return " ".join(tokens)

def execute_llm_query(query: str, client: genai.Client) -> str:
    """Sends the processed query to the Gemini API and returns the response."""
    
    system_guide = "You are a specialized Question Answering engine for technical and general knowledge. Your response should be direct, informative, and complete."
    
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=f"User Query: {query}",
        config={'system_instruction': system_guide}
    )
    return response.text.strip()

def cli_main_interface():
    """Main execution loop for the Command Line Interface application."""
    print("🚀 NLP Q&A CLI Tool initialized. Type 'exit' or 'quit' to terminate.")
    
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        print("🚨 Fatal Error: GEMINI_API_KEY not found. Check your .env file or environment variables.")
        return

    try:
        llm_client = genai.Client(api_key=gemini_key)
    except Exception as e:
        print(f"🚨 Initialization failed: Could not connect to LLM service. Details: {e}")
        return

    while True:
        try:
            # Accept natural-language question
            user_question = input("\n[Q] Enter your question: ")
            
            if user_question.lower() in ['quit', 'exit']:
                print("\n✅ CLI tool shut down. Goodbye!")
                break

            if not user_question.strip():
                continue

            # Apply preprocessing
            sanitized_question = refine_query(user_question)
            
            print(f"\n[LOG] Original Input: '{user_question}'")
            print(f"[LOG] Sanitized Query: '{sanitized_question}'")
            print("[LOG] Querying LLM...")

            # Get response
            llm_result = execute_llm_query(sanitized_question, llm_client)
            
            # Display final answer
            print("\n================ LLM RESPONSE ================")
            print(llm_result)
            print("==============================================")

        except Exception as e:
            print(f"\n⚠️ An unexpected error occurred during execution: {e}")

if __name__ == "__main__":
    cli_main_interface()