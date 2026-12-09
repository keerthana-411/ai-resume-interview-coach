# Viva preparation: be ready to explain these

**Why embeddings instead of keyword matching?** Embeddings capture meaning, so "built dashboards" matches "data visualization". Keywords miss synonyms.

**What is cosine similarity?** The cosine of the angle between two vectors. Closer to 1 means more similar in meaning.

**Why average chunk embeddings?** MiniLM only reads about 256 tokens, so a long resume is split into 150-word chunks and the vectors are averaged.

**Why 0.4 / 0.6 weights for the match score?** Skill coverage is more concrete and interpretable, so it gets more weight. Be ready to say these are tunable and how you would validate them.

**How does FLAN-T5 generate questions?** It is an encoder-decoder model fine-tuned on instructions. We give a prompt and sample output with temperature 0.9 for variety.

**What is STAR?** Situation, Task, Action, Result, a standard structure for behavioral answers.

**How does Whisper work?** An encoder-decoder transformer trained on 680k hours of speech for transcription.

**Why SQLite?** Zero setup, file based, enough for single-user progress tracking.

**What are the limitations?** Keyword skill list, heuristic scoring, no human validation yet. Say this openly and present your evaluation as the fix.

**What did you change or add yourself?** Prepare a real answer, such as the evaluation study, more skills, tuned weights, or a NER model.

## Practice
Open app.py and app_gradio.py and explain each function aloud. Change one weight, rerun, and describe what changed.
