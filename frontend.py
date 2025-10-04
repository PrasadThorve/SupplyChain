# chatbot.py

import streamlit as st
import requests

st.set_page_config(page_title="Supplier ChatBot", page_icon="🤖")

st.title("Supply Chain ChatBot")
st.write("Ask questions about your supplier data.")

# Chat history
if "history" not in st.session_state:
    st.session_state.history = []

# User input
user_input = st.text_input("Ask a question:")

if st.button("Send") and user_input:
    # Call Flask API
    try:
        response = requests.post(
            "http://127.0.0.1:5000/query",
            json={"question": user_input}
        )
        if response.status_code == 200:
            answer = response.json()["answer"]
        else:
            answer = "Error: " + response.text
    except Exception as e:
        answer = f"Error: {e}"

    # Append to history
    st.session_state.history.append({"user": user_input, "bot": answer})

# Display chat
for chat in st.session_state.history:
    st.markdown(f"**You:** {chat['user']}")
    st.markdown(f"**Bot:** {chat['bot']}")
    st.markdown("---")
