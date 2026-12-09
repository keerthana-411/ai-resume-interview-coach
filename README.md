# AI Resume & Interview Coach

An NLP-based platform that analyzes a resume against a job description and runs a mock interview with automated feedback. Built with Hugging Face models.

## Problem statement
Fresh graduates rarely get feedback on how well their resume fits a role or how well they answer interview questions. This project provides instant, automated feedback on both.

## Features
- Resume parsing from PDF or pasted text
- Semantic resume-to-job-description matching (Sentence-Transformers embeddings)
- Skill-gap detection and resume improvement tips
- Role-specific interview question generation (FLAN-T5)
- Answer scoring on relevance, length, STAR structure and filler words
- Voice answers via speech-to-text (Whisper)
- Progress tracking with SQLite and score charts

## Architecture
```mermaid
flowchart LR
    A[Resume PDF / text] --> B[Text extraction - pypdf]
    C[Job description] --> D[Skill extraction]
    B --> D
    B --> E[Embeddings - all-MiniLM-L6-v2]
    C --> E
    E --> F[Cosine similarity]
    D --> G[Skill coverage]
    F --> H[Match score]
    G --> H
    D --> I[Question generation - FLAN-T5]
    I --> J[User answer - text or Whisper voice]
    J --> K[Answer scoring]
    H --> L[(SQLite progress DB)]
    K --> L
    L --> M[Progress dashboard]
```

## Scoring method
- Resume match = 0.4 x semantic similarity + 0.6 x skill coverage
- Answer score = 0.4 x relevance + 0.2 x length + 0.25 x STAR structure + 0.15 x clarity (fewer filler words)

## Models used
| Task | Model |
|---|---|
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Question generation | google/flan-t5-base |
| Speech to text | openai/whisper-base |

## Project structure
```
app.py                  Streamlit version (run locally)
app_gradio.py           Gradio version (Colab / Hugging Face Spaces)
AI_Resume_Interview_Coach_Colab.ipynb
requirements.txt        Streamlit dependencies
requirements_gradio.txt Gradio dependencies
docs/                   Report outline and viva preparation
```

## Run locally (Streamlit)
```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Run in Google Colab (Gradio)
Upload `AI_Resume_Interview_Coach_Colab.ipynb` to colab.research.google.com and run all cells.

## Limitations
- Skill extraction uses a fixed keyword list
- Answer scoring is heuristic and has not been validated against human raters
- Generated questions can be generic

## Future work
- Fine-tune a NER model for skill extraction on a labelled resume dataset
- Validate scores against human ratings on a test set
- Add sentiment and confidence analysis of spoken answers
- Deploy on Hugging Face Spaces

## Development and AI assistance disclosure
**AI Assistance and Contribution Statement**

The initial code structure and development process were supported by an AI assistant (ChatGPT). I reviewed, understood, tested, and modified the code according to my project requirements. I also worked on understanding the project workflow, organizing the application files, integrating the user interface, and preparing the project documentation. This project helped me improve my practical knowledge of Python, AI-based applications, and application development.
## Author
RACHAPALEM KIRANA KEERTHANA, B.Tech CSE (Data Science), Your College
