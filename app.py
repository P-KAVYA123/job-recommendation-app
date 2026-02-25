import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2

st.title("💼 Job Recommendation System")
st.write("Upload resume OR select/type your skills")

# Load data
data = pd.read_csv("jobs.csv")

# Category filter
category = st.selectbox(
    "Select Job Category",
    ["All"] + list(data["Category"].unique())
)

if category != "All":
    data = data[data["Category"] == category]

# -------- Skill suggestions --------
all_skills = set()
for skills in data["Skills"]:
    for skill in skills.split():
        all_skills.add(skill)

selected_skills = st.multiselect(
    "Select your skills",
    sorted(list(all_skills))
)

# -------- Resume upload --------
uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")

resume_text = ""

if uploaded_file is not None:
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    for page in pdf_reader.pages:
        resume_text += page.extract_text()
    st.success("Resume uploaded successfully!")

# -------- Manual input --------
manual_skills = st.text_input("Or type skills manually")

# Combine all inputs
user_skills = resume_text + " " + " ".join(selected_skills) + " " + manual_skills

# -------- Recommendation --------
vectorizer = CountVectorizer()
skill_matrix = vectorizer.fit_transform(data['Skills'])
if st.button("Recommend Jobs"):
    if user_skills.strip() == "":
        st.warning("Please upload resume or enter skills")
    else:
        vectorizer = CountVectorizer()
        skill_matrix = vectorizer.fit_transform(data['Skills'])

        user_vector = vectorizer.transform([user_skills])
        similarity = cosine_similarity(user_vector, skill_matrix)

        scores = similarity[0]
        top_jobs = scores.argsort()[::-1][:5]

        st.subheader("Top Job Matches")

        user_skill_set = set(user_skills.lower().split())

        for index in top_jobs:
            job = data.iloc[index]['Job_Role']
            job_skills = data.iloc[index]['Skills'].lower().split()

            match_percent = round(scores[index] * 100, 2)
            missing_skills = set(job_skills) - user_skill_set

            st.markdown(f"### {job}")

            # Progress bar
            st.progress(match_percent / 100)

            st.write(f"Match Score: {match_percent}%")

            if missing_skills:
                st.warning("Missing skills: " + ", ".join(missing_skills))
            else:
                st.success("Perfect match! You have all required skills.")

            st.write("---")

