# app.py

from flask import Flask, request, jsonify
from dotenv import load_dotenv
import os

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Load FAISS vector DB
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = FAISS.load_local("vector_db/faiss_index", embeddings, allow_dangerous_deserialization=True)
retriever = db.as_retriever()

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=openai_api_key)

# Flask app
app = Flask(__name__)

@app.route("/query", methods=["POST"])
def query_vector_db():
    data = request.json
    question = data.get("question", "")
    if not question:
        return jsonify({"error": "No question provided"}), 400

    # Retrieve relevant docs
    relevant_docs = retriever.get_relevant_documents(question)
    context = "\n".join([doc.page_content for doc in relevant_docs])

    # Prepare prompt
    system_prompt = "You are a helpful assistant that answers questions based on the provided context."
    final_prompt = f"""
    {system_prompt}

    Context: {context}

    Question: {question}
    """

    # Get answer from LLM
    response = llm.invoke(final_prompt)
    answer = response.content

    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
