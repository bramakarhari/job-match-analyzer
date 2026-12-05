import streamlit as st
import requests

API = "https://job-match-analyzer-api.onrender.com"

st.set_page_config(page_title="AI Job Match Analyzer", page_icon="📄", layout="wide")

if "result" not in st.session_state:
    st.session_state.result = None
if "analysis_id" not in st.session_state:
    st.session_state.analysis_id = None

st.title("📄 Mini Document & Job-Match Analyzer")
st.caption("Compare your resume with a job description using AI.")

resume_file = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt"])
resume_text = st.text_area("Or paste your resume text", height=180)
job_description = st.text_area("Paste the job description", height=220)

if st.button("Analyze Resume", type="primary"):
    if not job_description.strip():
        st.warning("Please enter a job description.")
    elif not resume_file and not resume_text.strip():
        st.warning("Please upload or paste your resume.")
    else:
        final_resume_text = resume_text.strip()

        # 1. Extract text if file uploaded
        if resume_file:
            try:
                with st.spinner("Extracting text..."):
                    files = {"file": (resume_file.name, resume_file.getvalue())}
                    upload_res = requests.post(f"{API}/api/upload", files=files, timeout=60)
                    if not upload_res.ok:
                        st.error(f"Upload failed: {upload_res.text}")
                        st.stop()
                    final_resume_text = upload_res.json().get("resume_text", "")
            except Exception as e:
                st.error(f"Error uploading file: {e}")
                st.stop()

        # 2. Send JSON to analyze endpoint
        data = {
            "resume_text": final_resume_text,
            "job_description": job_description.strip()
        }

        try:
            with st.spinner("Analyzing..."):
                response = requests.post(f"{API}/api/analyze", json=data, timeout=120)

            if response.ok:
                result = response.json()
                st.session_state.result = result
                st.session_state.analysis_id = result.get("analysis_id")
                st.success("Analysis completed!")
            else:
                st.error(f"Analysis failed: HTTP {response.status_code}")
                st.code(response.text)
        except Exception as e:
            st.error(f"Error connecting to backend: {e}")

# ==================================================
# DISPLAY RESULTS
# ==================================================
result = st.session_state.result

if result:
    st.divider()
    st.subheader("Analysis Result")
    
    score = result.get("match_score", 0)
    st.metric("Resume Match Score", f"{score}/100")
    st.progress(max(0.0, min(float(score) / 100, 1.0)))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Matching Skills")
        for skill in result.get("matching_skills", []): st.write(f"✅ {skill}")
    with col2:
        st.subheader("Missing Skills")
        for skill in result.get("missing_skills", []): st.write(f"📌 {skill}")

    st.subheader("Interview Questions (3)")
    for i, q in enumerate(result.get("interview_questions", []), 1): st.write(f"{i}. {q}")

    with st.expander("View Full Analysis JSON"):
        st.json(result)

    # ==================================================
    # FOLLOW-UP (ASK)
    # ==================================================
    st.divider()
    st.subheader("Ask a Follow-up Question")
    followup_question = st.text_input("Ask something about your resume")

    if st.button("Ask AI"):
        if not followup_question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Getting answer..."):
                    payload = {
                        "analysis_id": st.session_state.analysis_id,
                        "question": followup_question.strip(),
                        "analysis": result,
                        "resume_text": "" # Optional, but keeps signature happy
                    }
                    # Notice we are using /api/ask here!
                    response = requests.post(f"{API}/api/ask", json=payload, timeout=60)

                if response.ok:
                    st.success("AI Answer:")
                    st.write(response.json().get("answer", ""))
                else:
                    st.error(f"Follow-up failed: HTTP {response.status_code}")
                    st.code(response.text)
            except Exception as e:
                st.error(f"Error: {e}")