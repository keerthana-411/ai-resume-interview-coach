"""AI Resume & Interview Coach (Gradio version for Google Colab / Hugging Face Spaces)."""
import re
import sqlite3
from datetime import datetime

import gradio as gr
import pandas as pd
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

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

print("Loading models (first run downloads them)...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
gen_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")


def generate_text(prompt, max_new_tokens=48):
    inputs = tok(prompt, return_tensors="pt")
    out = gen_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.9)
    return tok.decode(out[0], skip_special_tokens=True).strip()


_asr = None


def get_asr():
    global _asr
    if _asr is None:
        _asr = pipeline("automatic-speech-recognition", model="openai/whisper-base")
    return _asr


def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, kind TEXT, role TEXT, score INTEGER)"
        )


def log_score(kind, role, score):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO sessions (ts, kind, role, score) VALUES (?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), kind, role, int(score)),
        )


def load_history():
    with sqlite3.connect(DB_PATH) as con:
        return pd.read_sql_query("SELECT ts, kind, role, score FROM sessions ORDER BY ts", con)


def read_pdf(path):
    reader = PdfReader(path)
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def extract_skills(text):
    t = text.lower()
    return sorted({s for s in SKILLS
                   if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", t)})


def embed_long(text, chunk_words=150):
    words = text.split()
    chunks = [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)] or [""]
    return embedder.encode(chunks, convert_to_tensor=True).mean(dim=0)


def match_resume(resume, jd):
    semantic = max(0.0, min(1.0, float(util.cos_sim(embed_long(resume), embed_long(jd)))))
    rs, js = set(extract_skills(resume)), set(extract_skills(jd))
    matched, missing = sorted(rs & js), sorted(js - rs)
    coverage = len(matched) / len(js) if js else 0.0
    score = round(100 * (0.4 * semantic + 0.6 * coverage))
    return {"score": score, "semantic": semantic, "coverage": coverage,
            "matched": matched, "missing": missing}


def resume_tips(resume):
    tips = []
    low = resume.lower()
    if len(resume.split()) < 150:
        tips.append("Resume looks short. Add project details and measurable outcomes.")
    if not re.search(r"\d+\s*%|\d+\s*(users|rows|records|students|participants|events)", low):
        tips.append("Add numbers to your achievements (for example 'improved accuracy by 12%').")
    if not re.search(r"github\.com|linkedin\.com", low):
        tips.append("Add your GitHub and LinkedIn links.")
    if "project" not in low:
        tips.append("Add a Projects section. It matters a lot for freshers.")
    return tips or ["Structure looks solid. Focus on closing the skill gaps."]


def analyze(pdf_path, pasted, role, jd):
    resume = read_pdf(pdf_path) if pdf_path else (pasted or "")
    if not resume.strip() or not (jd or "").strip():
        return "Please provide both a resume and a job description.", []
    res = match_resume(resume, jd)
    log_score("Resume match", role, res["score"])
    md = (
        f"### Match score: {res['score']}/100\n"
        f"- Semantic similarity: {res['semantic']:.0%}\n"
        f"- Skill coverage: {res['coverage']:.0%}\n\n"
        f"**Matched skills:** {', '.join(res['matched']) or 'None found'}\n\n"
        f"**Missing skills:** {', '.join(res['missing']) or 'None, great coverage'}\n\n"
        "**Suggestions:**\n" + "\n".join(f"- {t}" for t in resume_tips(resume))
    )
    return md, res["missing"] + res["matched"]


def make_questions(role, skills):
    topics = ((skills or ["python", "sql", "data analysis"]) + ["teamwork", "problem solving"])[:5]
    qs = []
    for topic in topics:
        prompt = (f"Write one interview question for a fresher applying for a {role} role "
                  f"that tests knowledge of {topic}.")
        qs.append(generate_text(prompt))
    return gr.update(choices=qs, value=qs[0])


def transcribe(audio_path):
    if not audio_path:
        return ""
    return get_asr()(audio_path, chunk_length_s=30)["text"].strip()


def evaluate(question, answer, role):
    if not question or not (answer or "").strip():
        return "Pick a question and write (or record) an answer first."
    relevance = max(0.0, min(1.0, float(util.cos_sim(
        embedder.encode(question, convert_to_tensor=True),
        embedder.encode(answer, convert_to_tensor=True)))))
    words, low = answer.split(), answer.lower()
    star = sum(1 for w in STAR_WORDS if w in low)
    fill = sum(low.count(f) for f in FILLERS)
    length = 1.0 if 40 <= len(words) <= 180 else 0.5 if len(words) >= 20 else 0.2
    total = round(100 * (0.4 * relevance + 0.2 * length + 0.25 * min(1.0, star / 4)
                         + 0.15 * max(0.0, 1 - fill * 0.1)))
    fb = []
    if relevance < 0.3:
        fb.append("Your answer drifts from the question. Address it directly in the first sentence.")
    if len(words) < 40:
        fb.append("Too short. Aim for 40 to 150 words with one concrete example.")
    if len(words) > 180:
        fb.append("Too long. Tighten it to the key points.")
    if star < 3:
        fb.append("Use the STAR structure: Situation, Task, Action, Result.")
    if fill:
        fb.append(f"Cut filler words (found {fill}).")
    log_score("Interview answer", role, total)
    return f"### Answer score: {total}/100\n" + "\n".join(f"- {f}" for f in (fb or ["Strong answer. Keep this structure."]))


def progress():
    h = load_history()
    if h.empty:
        return "No sessions yet. Analyze a resume or evaluate an answer first.", pd.DataFrame(
            {"n": [], "score": [], "kind": []}), h
    h = h.reset_index(drop=True)
    h["n"] = h.index + 1
    summary = (f"**Sessions:** {len(h)}  |  **Average:** {h['score'].mean():.0f}/100  |  "
               f"**Best:** {h['score'].max()}/100")
    return summary, h[["n", "score", "kind"]], h.iloc[::-1]


init_db()

with gr.Blocks(title="AI Resume & Interview Coach") as demo:
    gr.Markdown("# AI Resume & Interview Coach\nNLP with Hugging Face: resume matching, skill gaps, mock interview feedback.")
    skills_state = gr.State([])

    with gr.Tab("Resume analyzer"):
        with gr.Row():
            with gr.Column():
                pdf = gr.File(label="Upload resume (PDF)", file_types=[".pdf"], type="filepath")
                pasted = gr.Textbox(label="...or paste resume text", lines=6)
            with gr.Column():
                role = gr.Textbox(label="Target role", value="Data Analyst")
                jd = gr.Textbox(label="Job description", lines=9)
        go = gr.Button("Analyze resume", variant="primary")
        result = gr.Markdown()
        go.click(analyze, [pdf, pasted, role, jd], [result, skills_state])

    with gr.Tab("Mock interview"):
        role_i = gr.Textbox(label="Interview role", value="Data Analyst")
        gen = gr.Button("Generate questions")
        question = gr.Dropdown(label="Choose a question", choices=[])
        mic = gr.Audio(sources=["microphone"], type="filepath", label="Record your answer (optional)")
        tr = gr.Button("Transcribe recording")
        answer = gr.Textbox(label="Your answer", lines=5)
        ev = gr.Button("Evaluate", variant="primary")
        feedback = gr.Markdown()
        gen.click(make_questions, [role_i, skills_state], question)
        tr.click(transcribe, mic, answer)
        ev.click(evaluate, [question, answer, role_i], feedback)

    with gr.Tab("My progress"):
        refresh = gr.Button("Refresh")
        summary = gr.Markdown()
        plot = gr.LinePlot(x="n", y="score", color="kind", title="Score over time")
        table = gr.Dataframe(label="History")
        refresh.click(progress, None, [summary, plot, table])

if __name__ == "__main__":
    demo.launch()
