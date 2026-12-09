"""AI Resume & Interview Platform
Resume vs job description matching + mock interview practice, built on Hugging Face models.
Run: streamlit run app.py
"""
import re
import sqlite3
from datetime import datetime

import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

st.set_page_config(page_title="AI Resume & Interview Coach", page_icon="🎯", layout="wide")

SKILLS = [
    "python", "sql", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch",
    "machine learning", "deep learning", "nlp", "data analysis", "data visualization",
    "power bi", "tableau", "excel", "statistics", "git", "github", "flask", "django",
    "streamlit", "java", "c++", "javascript", "html", "css", "mysql", "mongodb",
    "hugging face", "matplotlib", "seaborn", "api", "oop", "data structures",
    "event management", "leadership", "communication", "teamwork", "problem solving",
]

STAR_WORDS = ["situation", "task", "action", "result", "because", "led", "built",
              "improved", "achieved", "learned", "team", "project"]
FILLERS = ["um", "uh", "like", "you know", "basically", "actually", "kind of", "sort of"]


DB_PATH = "progress.db"


def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, kind TEXT, role TEXT, score INTEGER)"
        )


def log_score(kind: str, role: str, score: int):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO sessions (ts, kind, role, score) VALUES (?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), kind, role, int(score)),
        )


def load_history() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query("SELECT * FROM sessions ORDER BY ts", con)


@st.cache_resource(show_spinner="Loading Whisper speech model (first use downloads it)...")
def load_asr():
    return pipeline("automatic-speech-recognition", model="openai/whisper-base")


def transcribe(audio_file) -> str:
    """Needs ffmpeg installed on the system to decode the recording."""
    return load_asr()(audio_file.getvalue(), chunk_length_s=30)["text"].strip()


def do_transcribe(i: int):
    audio = st.session_state.get(f"aud_{i}")
    if audio is not None:
        st.session_state[f"ans_{i}"] = transcribe(audio)


@st.cache_resource(show_spinner="Loading Hugging Face models (first run downloads them)...")
def load_models():
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

    def generator(prompt, max_new_tokens=48):
        inputs = tok(prompt, return_tensors="pt")
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.9)
        return tok.decode(out[0], skip_special_tokens=True).strip()

    return embedder, generator


def read_pdf(file) -> str:
    reader = PdfReader(file)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def extract_skills(text: str) -> list[str]:
    t = text.lower()
    found = set()
    for skill in SKILLS:
        if re.search(rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])", t):
            found.add(skill)
    return sorted(found)


def embed_long(embedder, text: str, chunk_words: int = 150):
    """MiniLM truncates long input, so embed chunks and average them."""
    words = text.split()
    chunks = [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)] or [""]
    emb = embedder.encode(chunks, convert_to_tensor=True)
    return emb.mean(dim=0)


def match_resume(embedder, resume: str, jd: str) -> dict:
    semantic = float(util.cos_sim(embed_long(embedder, resume), embed_long(embedder, jd)))
    semantic = max(0.0, min(1.0, semantic))
    resume_skills = set(extract_skills(resume))
    jd_skills = set(extract_skills(jd))
    matched = sorted(resume_skills & jd_skills)
    missing = sorted(jd_skills - resume_skills)
    coverage = len(matched) / len(jd_skills) if jd_skills else 0.0
    score = round(100 * (0.4 * semantic + 0.6 * coverage))
    return {"score": score, "semantic": semantic, "coverage": coverage,
            "matched": matched, "missing": missing, "resume_skills": sorted(resume_skills)}


def resume_tips(resume: str) -> list[str]:
    tips = []
    if len(resume.split()) < 150:
        tips.append("Resume looks short. Add project details and measurable outcomes.")
    if not re.search(r"\d+\s*%|\d+\s*(users|rows|records|students|participants|events)", resume.lower()):
        tips.append("Add numbers to your achievements (for example 'improved accuracy by 12%').")
    if not re.search(r"github\.com|linkedin\.com", resume.lower()):
        tips.append("Add your GitHub and LinkedIn links.")
    if not re.search(r"project", resume.lower()):
        tips.append("Add a Projects section. It matters a lot for freshers.")
    return tips or ["Structure looks solid. Focus on closing the skill gaps."]


def generate_questions(generator, role: str, skills: list[str], n: int = 5) -> list[str]:
    topics = (skills + ["teamwork", "problem solving", "event management"])[:n]
    questions = []
    for topic in topics:
        prompt = (f"Write one interview question for a fresher applying for a {role} role "
                  f"that tests knowledge of {topic}.")
        questions.append(generator(prompt))
    return questions


def evaluate_answer(embedder, question: str, answer: str) -> dict:
    relevance = float(util.cos_sim(embedder.encode(question, convert_to_tensor=True),
                                   embedder.encode(answer, convert_to_tensor=True)))
    relevance = max(0.0, min(1.0, relevance))
    words = answer.split()
    lower = answer.lower()
    star_hits = sum(1 for w in STAR_WORDS if w in lower)
    filler_hits = sum(lower.count(f) for f in FILLERS)

    length_score = 1.0 if 40 <= len(words) <= 180 else 0.5 if len(words) >= 20 else 0.2
    structure_score = min(1.0, star_hits / 4)
    clarity_score = max(0.0, 1 - filler_hits * 0.1)
    total = round(100 * (0.4 * relevance + 0.2 * length_score + 0.25 * structure_score + 0.15 * clarity_score))

    feedback = []
    if relevance < 0.3:
        feedback.append("Your answer drifts from the question. Address it directly in the first sentence.")
    if len(words) < 40:
        feedback.append("Too short. Aim for 40 to 150 words with one concrete example.")
    if len(words) > 180:
        feedback.append("Too long. Tighten it to the key points.")
    if star_hits < 3:
        feedback.append("Use the STAR structure: Situation, Task, Action, Result.")
    if filler_hits:
        feedback.append(f"Cut filler words (found {filler_hits}).")
    return {"score": total, "relevance": relevance, "words": len(words),
            "feedback": feedback or ["Strong answer. Keep this structure."]}


init_db()
embedder, generator = load_models()

st.title("AI Resume & Interview Coach")
st.caption("NLP with Hugging Face: semantic resume matching, skill-gap analysis, and mock interview feedback.")

tab1, tab2, tab3 = st.tabs(["Resume analyzer", "Mock interview", "My progress"])

with tab1:
    left, right = st.columns(2)
    with left:
        uploaded = st.file_uploader("Upload resume (PDF)", type=["pdf"])
        pasted = st.text_area("...or paste resume text", height=160)
    with right:
        role = st.text_input("Target role", "Data Analyst")
        jd = st.text_area("Paste the job description", height=230)

    resume_text = read_pdf(uploaded) if uploaded else pasted

    if st.button("Analyze resume", type="primary"):
        if not resume_text.strip() or not jd.strip():
            st.warning("Please provide both a resume and a job description.")
        else:
            res = match_resume(embedder, resume_text, jd)
            st.session_state["role"] = role
            log_score("Resume match", role, res["score"])
            st.session_state["skills_for_questions"] = res["missing"] + res["matched"]

            c1, c2, c3 = st.columns(3)
            c1.metric("Match score", f"{res['score']}/100")
            c2.metric("Semantic similarity", f"{res['semantic']:.0%}")
            c3.metric("Skill coverage", f"{res['coverage']:.0%}")

            a, b = st.columns(2)
            a.subheader("Matched skills")
            a.write(", ".join(res["matched"]) or "None found")
            b.subheader("Missing skills")
            b.write(", ".join(res["missing"]) or "None, great coverage")

            st.subheader("Suggestions")
            for tip in resume_tips(resume_text):
                st.write(f"- {tip}")

with tab2:
    role_i = st.text_input("Interview role", st.session_state.get("role", "Data Analyst"), key="role_i")
    if st.button("Generate questions"):
        base = st.session_state.get("skills_for_questions", ["python", "sql", "data analysis"])
        st.session_state["questions"] = generate_questions(generator, role_i, base)

    for i, q in enumerate(st.session_state.get("questions", [])):
        st.markdown(f"**Q{i + 1}. {q}**")
        st.audio_input("Record your answer (optional)", key=f"aud_{i}")
        st.button("Transcribe recording", key=f"tr_{i}", on_click=do_transcribe, args=(i,))
        ans = st.text_area("Your answer", key=f"ans_{i}", height=120)
        if st.button("Evaluate", key=f"eval_{i}") and ans.strip():
            r = evaluate_answer(embedder, q, ans)
            log_score("Interview answer", role_i, r["score"])
            st.metric("Answer score", f"{r['score']}/100")
            for f in r["feedback"]:
                st.write(f"- {f}")
        st.divider()

with tab3:
    hist = load_history()
    if hist.empty:
        st.info("No sessions yet. Analyze a resume or evaluate an answer to start tracking progress.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Sessions logged", len(hist))
        m2.metric("Average score", f"{hist['score'].mean():.0f}/100")
        m3.metric("Best score", f"{hist['score'].max()}/100")
        st.subheader("Score over time")
        st.line_chart(hist.pivot_table(index="ts", columns="kind", values="score"))
        st.subheader("History")
        st.dataframe(hist.sort_values("ts", ascending=False), use_container_width=True)
