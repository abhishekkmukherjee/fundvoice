# MF Voice Assistant

A voice + chat assistant for your website that answers visitors' questions about
mutual funds, grounded in **your own documents** (RAG) using the **Gemini API**.

- 🎤 Voice in/out in the browser (Chrome/Edge) — no paid speech service to start
- 🧠 Gemini `2.5-flash` for answers
- 📄 Your PDFs/Word docs power the answers (no model training needed)
- ⚖️ Built-in SEBI-style compliance guardrails

> **Not legal/compliance advice.** Mutual funds are regulated. Review the guardrails
> in `backend/prompts.py` with a qualified person before going live.

---

## How it works

```
Visitor speaks 🎤 → browser speech-to-text → backend
   backend: find relevant chunks from YOUR docs (Chroma) + ask Gemini
   → reply text → browser reads it aloud 🔊
```

"Trained on your data" = **RAG**: your documents are chunked, embedded, and searched
at question time. To update the bot's knowledge, just change the files and re-run
`ingest.py`. You never retrain a model.

---

## Setup (Windows / PowerShell)

**1. Get a free Gemini API key:** https://aistudio.google.com/app/apikey

**2. Create your `.env`:**
```powershell
Copy-Item .env.example .env
# then open .env and paste your key
```

**3. Install Python deps** (Python 3.10+):
```powershell
cd "D:\Abhishek\mf voice\backend"
python -m venv ..\.venv
..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**4. Add your data:** drop PDF/Word files into the `data\` folder.

**5. Ingest your documents:**
```powershell
python ingest.py
```

**6. Run the server:**
```powershell
uvicorn main:app --reload --port 8000
```

**7. Open** http://localhost:8000 — tap the mic and talk, or type.

---

## Project layout

```
mf voice/
├─ backend/
│  ├─ main.py        FastAPI server + /chat endpoint + serves the widget
│  ├─ rag.py         embeddings, vector search, Gemini call
│  ├─ ingest.py      load your docs → chunk → embed → store
│  ├─ prompts.py     assistant personality + COMPLIANCE rules  ← review this
│  ├─ config.py      settings & paths
│  └─ requirements.txt
├─ frontend/
│  └─ index.html     the voice/chat widget
├─ data/             ← your PDFs/Word files go here
├─ .env.example      copy to .env, add your key
└─ README.md
```

---

## Roadmap (next upgrades)

1. **Better voice** — swap browser speech for the **Gemini Live API** (real-time,
   natural audio) or ElevenLabs TTS.
2. **Embed on your real site** — the widget can become a floating bubble via an
   `<iframe>` or a small script tag.
3. **Sources & citations** — show which document each answer came from.
4. **Analytics & handoff** — log questions, add "talk to a human" escalation.
5. **Multi-language** — add Hindi/Hinglish later.
```
