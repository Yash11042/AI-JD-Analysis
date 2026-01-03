import streamlit as st
import numpy as np
import pandas as pd
import re
import spacy
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume–JD Match", layout="wide")
st.title("AI Resume–JD Match Analytics")

nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    doc = nlp(text)
    return " ".join([t.lemma_ for t in doc if not t.is_stop])

def similarity_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume_text, jd_text])
    # convert sparse matrix to a dense numpy array before slicing to avoid spmatrix __getitem__ issues
    from scipy.sparse import issparse
    if issparse(vectors):
        arr = np.asarray(vectors.todense())
    else:
        arr = np.asarray(vectors)
    # compute cosine similarity between the two row vectors; result is a 1x1 matrix
    score_matrix = cosine_similarity(arr[0:1], arr[1:2])
    return round(float(score_matrix[0][0]) * 100, 2)

skills_df = pd.read_csv("skills.csv")
skill_list = skills_df["skill"].str.lower().tolist()

resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
jd_file = st.file_uploader("Upload Job Description (TXT)", type=["txt"])

if resume_file and jd_file:
    with st.spinner("Analyzing resume..."):
        reader = PdfReader(resume_file)
        resume_text = "".join(
            page.extract_text() or "" for page in reader.pages
        ).lower()

        jd_text = jd_file.read().decode("utf-8").lower()

        clean_resume = clean_text(resume_text)
        clean_jd = clean_text(jd_text)

        score = similarity_score(clean_resume, clean_jd)

    st.metric("Match Score (%)", score)
    st.success("Analysis complete ")
