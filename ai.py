import os 
from dotenv import load_dotenv
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
#langchian tracking
os.environ["LANGCHAIN_TRACING_V2"] = "true"
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
LANGCHAIN_PROJECT_NAME = os.getenv("LANGCHAIN_PROJECT_NAME")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import Ollama   
import streamlit as st 

# prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that translates English to French."),
        ("user", "Question: {question}"),
    ]
)

def genrate_response(question, engine, temperature, max_tokens):
    llm = Ollama(model=engine, temperature=temperature) 
    parser = StrOutputParser()
    chain = prompt | llm | parser
    answer = chain.invoke({"question": question})
    return answer

# streamlit app
st.title("Aivora - AI Chatbot")

# sidebar for user input
st.sidebar.title("Chatbot Settings")
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7, step=0.1)
max_tokens = st.sidebar.slider("Max Tokens", min_value=10, max_value=1000, value=100, step=10)
engine = st.sidebar.selectbox("Select Engine", ["gemma:2b"])

# user input
st.write("Ask a question to the chatbot:")
user_input = st.text_input("Your Question", "")

if user_input:
    with st.spinner("Generating response..."):
        response = genrate_response(user_input, engine, temperature, max_tokens)
    st.write("Chatbot Response:")
    st.write(response)

elif not user_input:   
    st.write("Please enter a question to get a response from the chatbot.")
