# app.py
import streamlit as st
import pickle
import numpy as np
from transformers import pipeline
from sentence_transformers import SentenceTransformer
from gtts import gTTS
import tempfile
import os
import speech_recognition as sr

st.set_page_config(page_title="🎤 Smruti’s Voice Chatbot")
st.title("🎤 Smruti’s Voice Chatbot")
st.write("Ask me anything about Smruti’s skills, education, or experience!")

# ---------------- Load Knowledge Base ----------------
with open("knowledge_base_data.pkl", "rb") as f:
    kb_data = pickle.load(f)

text_chunks = kb_data["text_chunks"]
index = kb_data["index"]

# ---------------- Setup Models ----------------
embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
llm_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    device=-1
)

# ---------------- Helper Function ----------------
def get_answer(question, top_k=3):
    q_emb = embedding_model.encode([question]).astype("float32")
    D, I = index.search(q_emb, top_k)
    context = " ".join([text_chunks[i] for i in I[0]])
    prompt = f"Answer the question based on context:\nContext: {context}\nQuestion: {question}\nAnswer:"
    result = llm_pipeline(prompt, max_length=200)[0]["generated_text"]
    return result

# ---------------- Text Input ----------------
st.subheader("💬 Ask via text")
user_text_input = st.text_input("Type your question here:")

if user_text_input:
    answer = get_answer(user_text_input)
    st.subheader("Answer:")
    st.write(answer)

    # TTS playback
    tts = gTTS(answer)
    tmp_mp3_path = os.path.join(tempfile.gettempdir(), "response_text.mp3")
    tts.save(tmp_mp3_path)
    st.audio(tmp_mp3_path, format="audio/mp3")

# ---------------- Demo Audio Select ----------------
st.subheader("🎤 Test Demo Audio Files")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
demo_files = {
    "Demo 1": os.path.join(BASE_DIR, "demo1.wav"),
    "Demo 2": os.path.join(BASE_DIR, "demo2.wav"),
    "Demo 3": os.path.join(BASE_DIR, "demo3.wav"),
}

selected_demo = st.selectbox("Choose a demo audio file to test:", list(demo_files.keys()))

if selected_demo:
    demo_path = demo_files[selected_demo]

    if not os.path.exists(demo_path):
        st.warning(f"File {os.path.basename(demo_path)} not found! Please add it to the app folder.")
    else:
        # Speech recognition
        recognizer = sr.Recognizer()
        try:
            with sr.AudioFile(demo_path) as source:
                audio_data = recognizer.record(source)
                try:
                    user_text = recognizer.recognize_google(audio_data)
                    st.success(f"Model heard: {user_text}")
                except sr.UnknownValueError:
                    st.error("Could not understand audio.")
                    user_text = ""
                except sr.RequestError as e:
                    st.error(f"Speech recognition error: {e}")
                    user_text = ""

            # Generate answer
            if user_text:
                answer = get_answer(user_text)
                st.subheader("Answer:")
                st.write(answer)

                # TTS playback
                tts = gTTS(answer)
                tmp_mp3_path = os.path.join(tempfile.gettempdir(), "response_demo.mp3")
                tts.save(tmp_mp3_path)
                st.audio(tmp_mp3_path, format="audio/mp3")

        except Exception as e:
            st.error(f"Error processing {os.path.basename(demo_path)}: {e}")
