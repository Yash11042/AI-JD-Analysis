import streamlit as st
import pandas as pd
from PyPDF2 import PdfReader
import resume_jd_match as core
import os
import google.generativeai as genai


st.set_page_config(page_title="AI Resume–JD Match", layout="wide")
st.title("AI Resume–JD Match Analytics")

os.environ["GOOGLE_API_KEY"] = "YOUR_GOOGLE_API_KEY"  # Replace with your key

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

skills_df = pd.read_csv("skills.csv")
skill_list = skills_df["skill"].str.lower().tolist()

resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
jd_file = st.file_uploader("Upload Job Description (TXT)", type=["txt"])

llm = ChatGoogleGenerativeAI(
    model_name="gemini-2.5-pro",  # Use model_name instead of model
    temperature=0.4,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

prompt = PromptTemplate(
    input_variables=["score", "matched", "missing", "jd"],
    template="""
You are an experienced hiring manager and ATS expert.

Resume Match Score: {score}%

Matched Skills:
{matched}

Missing Skills:
{missing}

Job Description:
{jd}

Give:
- Resume improvement suggestions
- Skills/projects to add
- ATS keyword optimization tips

Use short bullet points.
"""
)

llm_chain = LLMChain(llm=llm, prompt=prompt)

if resume_file and jd_file:
    with st.spinner("Analyzing resume..."):
        # Extract resume text
        reader = PdfReader(resume_file)
        resume_text = "".join(
            p.extract_text() or "" for p in reader.pages
        ).lower()

        # Extract JD text
        jd_text = jd_file.read().decode("utf-8").lower()

        # Run your core analysis
        score, matched, missing = core.run_analysis(
            resume_text, jd_text, skill_list
        )

    # Display match results
    st.metric("Match Score (%)", score)
    st.write(" Matched Skills:", matched)
    st.write(" Missing Skills:", missing)

    # Generate AI suggestions
    st.subheader(" AI Resume Suggestions")
    with st.spinner("Generating suggestions using LangChain + Google GenAI..."):
        # Limit JD text to 3000 chars to avoid token issues
        suggestions = llm_chain.run(
            score=score,
            matched=", ".join(matched),
            missing=", ".join(missing),
            jd=jd_text[:3000]
        )

    st.markdown(suggestions)






