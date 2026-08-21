import streamlit as st
import ollama
import numpy as np

st.title("⚛ My First Ragbot")
with open("day3.txt", "r") as file:
    text=file.read()
chunks=text.split("\n\n")
chunk_vectors =[]
for chunk in chunks :
    response=ollama.embed(
       model="nomic-embed-text",
       input=chunk
    )
    vector=response["embeddings"][0]
    chunk_vectors.append(vector)

question = st.chat_input("Ask Input")
if question:
    with st.chat_message("user"):
        st.write(question)
    response=ollama.embed(
        model = "nomic-embed-text",
        input=question
    )
    question_vector = response["embeddings"][0]

    #similarity Search
    score=[]
    for vector in chunk_vectors:
        similarity = np.dot(question_vector,vector)/(
            np.linalg.norm(question_vector)*
            np.linalg.norm(vector)
        )
        score.append(similarity)
    #finding best chunk
    best_index = np.argmax(score)
    best_chunk = chunks[best_index]

    # Create prompt
    prompt = f"""
Context:
{best_chunk}

Question:
{question}
"""
    # ask ollama 
    response = ollama.chat(
        model="gemma",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    answer = response.message.content

    # display answer
    with st.chat_message("assistant"):
        st.write(answer)