import streamlit as st

st.set_page_config(page_title="Debug App", layout="centered")

st.title(" Streamlit Debug Mode")
st.write("If you see this, Streamlit UI is working.")

st.write("Step 1: Basic rendering OK")

# ---- Test pandas ----
try:
    import pandas as pd
    st.write("Step 2: Pandas imported")
except Exception as e:
    st.error(f"Pandas error: {e}")
    st.stop()

# ---- Test spaCy ----
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    st.write("Step 3: spaCy model loaded")
except Exception as e:
    st.error("spaCy model error ❌")
    st.error(e)
    st.stop()

# ---- Test skills.csv ----
try:
    skills_df = pd.read_csv("skills.csv")
    st.write("Step 4: skills.csv loaded")
    st.dataframe(skills_df.head())
except Exception as e:
    st.error("skills.csv error ❌")
    st.error(e)
    st.stop()

st.success("🎉 All checks passed. App is safe.")
