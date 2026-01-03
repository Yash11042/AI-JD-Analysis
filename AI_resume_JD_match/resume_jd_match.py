import pandas as pd
import numpy as np
import re
import spacy
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


#loading nlp model

nlp = spacy.load("en_core_web_sm")

def read_resume(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text.lower()

#reading job description

def read_jd(jd_path):
    with open(jd_path, 'r', encoding='utf-8') as file:
        text = file.read()
    return text.lower()

#cleaning text  

def clean_text(text):
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if not token.is_stop]
    return " ".join(tokens)

#skills extractions
def extract_skills(text , skills_list):
    skills_found = []
    for skill in skills_list:
        if skill in text:
            skills_found.append(skill)
    return list(set(skills_found))

#similarity calculation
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

def run_analysis(resume_text, jd_text, skill_list):
    # clean text
    clean_resume = clean_text(resume_text)
    clean_jd = clean_text(jd_text)

    # extract skills
    resume_skills = extract_skills(clean_resume, skill_list)
    jd_skills = extract_skills(clean_jd, skill_list)

    matched_skills = list(set(resume_skills) & set(jd_skills))
    missing_skills = list(set(jd_skills) - set(resume_skills))

    # similarity score
    match_score = similarity_score(clean_resume, clean_jd)

    return match_score, matched_skills, missing_skills


#main function

if __name__ == "__main__":
    print("Run analysis module loaded successfully.")


    resume_text = read_resume(r"D:\AI_resume_JD_match\1DA_YASH_TIWARI (1).pdf")
    jd_text = read_jd("jd.txt")

    clean_resume = clean_text(resume_text)
    clean_jd = clean_text(jd_text)

    skills_df = pd.read_csv(r"D:\AI_resume_JD_match\skills.csv")
    skill_list = skills_df["skill"].str.lower().tolist()

    resume_skills = extract_skills(clean_resume, skill_list)
    jd_skills = extract_skills(clean_jd, skill_list)

    matched_skills = list(set(resume_skills) & set(jd_skills))
    missing_skills = list(set(jd_skills) - set(resume_skills))

    match_score = similarity_score(clean_resume, clean_jd)

    result = {
        "Match Score (%)": match_score,
        "Resume Skills": ", ".join(resume_skills),
        "JD Skills": ", ".join(jd_skills),
        "Matched Skills": ", ".join(matched_skills),
        "Missing Skills": ", ".join(missing_skills)
    }

    output_df = pd.DataFrame([result])
    output_df.to_csv("output_match_results.csv", index=False)

    print("\nAI Resume–JD Match Analysis Complete\n")
    print(output_df)
