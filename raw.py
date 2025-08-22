import streamlit as st
import google.generativeai as genai
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -----------------------------
# 1. Configure Gemini API Key
# -----------------------------
# IMPORTANT: Replace "YOUR_GEMINI_KEY" with your actual Gemini API key.
# You can get a key from https://aistudio.google.com/
genai.configure(api_key="enter_your_own_key")
gemini_model = genai.GenerativeModel("gemini-1.5-flash")

# -----------------------------
# 2. Setup RAG Components
# -----------------------------
# Define a knowledge base of code snippets and descriptions.
# This list is crucial for the RAG part of the system to work.
documents = [
    "def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n-i-1):\n            if arr[j] > arr[j+1]:\n                arr[j], arr[j+1] = arr[j+1], arr[j]",
    "Python function to perform a merge sort algorithm. It recursively divides the array into two halves, sorts them, and then merges the sorted halves.",
    "A class in Python is a blueprint for creating objects. An object is an instance of a class, and it can have attributes (variables) and methods (functions).",
    "JavaScript function to fetch data from an API using the fetch() method, which returns a Promise. Async/await syntax can be used for cleaner code.",
    "A C++ program to find the factorial of a number using a recursive function. A recursive function is one that calls itself.",
    "SQL query to join two tables: 'employees' and 'departments' on a common column, 'department_id'. The query selects the employee's name and the department's name."
]


# Load embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# Create FAISS index
doc_embeddings = embedder.encode(documents)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))

# Load small code generation model
# This is a lightweight model for demonstration. For better quality, consider larger models.
CODEGEN_MODEL = "Salesforce/codegen-350M-multi"
tokenizer = AutoTokenizer.from_pretrained(CODEGEN_MODEL)
local_model = AutoModelForCausalLM.from_pretrained(CODEGEN_MODEL)
generator = pipeline("text-generation", model=local_model, tokenizer=tokenizer)

# -----------------------------
# 3. Helper Functions
# -----------------------------

def retrieve_context(query, k=3):
    """Retrieve top-k relevant docs for query"""
    q_emb = embedder.encode([query])
    D, I = index.search(np.array(q_emb), k)
    return [documents[i] for i in I[0]]

def generate_code(prompt, language, difficulty, use_case):
    """Use RAG for code generation"""
    context_docs = retrieve_context(prompt, k=3)
    context = "\n".join(context_docs)

    enhanced_prompt = f"""
    Context from knowledge base:
    {context}

    Generate {language} code.
    Difficulty: {difficulty}.
    Use-case: {use_case}.
    Task: {prompt}.
    Please provide clean, structured, and commented code.
    """

    result = generator(enhanced_prompt, max_length=400, num_return_sequences=1)
    return result[0]["generated_text"]

# Keep Explain, Debug, Refactor with Gemini
def explain_code(code):
    response = gemini_model.generate_content(f"Explain the following code line by line:\n{code}")
    return response.text

def debug_code(code):
    response = gemini_model.generate_content(f"Debug this code and suggest fixes:\n{code}")
    return response.text

def refactor_code(code):
    response = gemini_model.generate_content(f"Refactor and optimize this code:\n{code}")
    return response.text

# -----------------------------
# 4. Streamlit UI
# -----------------------------
st.set_page_config(page_title="AI Code Generator", layout="wide")
st.title("AI Code Generator with Explanations & Debugging")

# Input: Natural language prompt
user_prompt = st.text_area("Enter your coding task (e.g., 'Write a Python function for merge sort'):")

# Dropdowns for parameters
col1, col2, col3 = st.columns(3)
with col1:
    selected_language = st.selectbox("Select Language", ["Python", "Java", "JavaScript", "C++", "SQL"])
with col2:
    difficulty = st.selectbox("Select Difficulty", ["Beginner", "Intermediate", "Advanced"])
with col3:
    use_case = st.selectbox("Select Use Case", ["General", "Web Development", "Data Science", "Algorithms"])

# Generate Code
if st.button("Generate Code"):
    if user_prompt.strip():
        # Display a spinner while generating code
        with st.spinner("Generating code... Please wait."):
            generated_code = generate_code(user_prompt, selected_language, difficulty, use_case)
        
        st.subheader("Generated Code")
        st.code(generated_code, language=selected_language.lower())
        
        # Export Option
        file_ext = {"Python": "py", "Java": "java", "JavaScript": "js", "C++": "cpp", "SQL": "sql"}[selected_language]
        st.download_button(
            label="⬇ Download Code",
            data=generated_code,
            file_name=f"generated_code.{file_ext}",
            mime="text/plain"
        )

# Explain Code
st.subheader("Explain Code")
code_to_explain = st.text_area("Paste code to explain", key="explain_area")
if st.button("Explain", key="explain_btn"):
    if code_to_explain.strip():
        with st.spinner("Getting explanation..."):
            explanation = explain_code(code_to_explain)
        st.write(explanation)

# Debug Code
st.subheader("Debug & Analyze Code")
code_to_debug = st.text_area("Paste code to debug", key="debug_area")
if st.button("Debug", key="debug_btn"):
    if code_to_debug.strip():
        with st.spinner("Debugging code..."):
            debugged = debug_code(code_to_debug)
        st.write(debugged)

# Refactor Code
st.subheader("Refactor & Optimize Code")
code_to_refactor = st.text_area("Paste code to refactor", key="refactor_area")
if st.button("Refactor", key="refactor_btn"):
    if code_to_refactor.strip():
        with st.spinner("Refactoring code..."):
            refactored = refactor_code(code_to_refactor)
        st.write(refactored)