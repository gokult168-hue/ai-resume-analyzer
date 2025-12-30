import streamlit as st
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline

# Load models (free & lightweight)
embedder = SentenceTransformer("all-MiniLM-L6-v2")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

def analyze_resume(resume_text, job_text):
    resume_emb = embedder.encode(resume_text, convert_to_tensor=True)
    job_emb = embedder.encode(job_text, convert_to_tensor=True)

    score = util.cos_sim(resume_emb, job_emb).item()
    match_score = round(score * 100, 2)

    suggestion = summarizer(
        f"Resume: {resume_text} Job: {job_text}",
        max_length=120,
        min_length=40,
        do_sample=False
    )[0]["summary_text"]

    return match_score, suggestion

# Streamlit UI
st.title("AI Resume Analyzer & Job Match")

resume = st.text_area("Paste Resume Text")
job = st.text_area("Paste Job Description")

if st.button("Analyze"):
    if resume and job:
        score, suggestion = analyze_resume(resume, job)
        st.metric("Match Score (%)", score)
        st.write("### AI Suggestions")
        st.write(suggestion)
    else:
        st.warning("Please paste both Resume and Job Description")
