# Logic Yard AI Internship

My work and notes from the Logic Yard AI internship, organised by day.

## Day 1 progress

### Learning
- [x] **LLMs**: notes + hands-on notebook (tokens, calling Gemini / Groq APIs, a reusable `ask()` helper)
- [x] **Generative AI**: quick refresher notes (from neural nets up to transformers and diffusion)
- [x] **Agentic AI**: notes, a notebook where I build an agent from scratch (tool calling + agent loop), and exercise solutions
- [ ] RAG
- [ ] n8n
- [ ] OpenClaw

### Build: AI chatbot
- [x] Basic chatbot using an LLM API (Groq) with a Flask backend and a simple web page
- [x] Prompt engineering (system prompt with role, rules and tone)
- [x] Conversation history (the whole chat is sent with every message)
- [x] Tool calling (calculator, date/time, live weather)
- [x] Error handling (bad API key, rate limits, timeouts, broken tool calls, server down)
- [x] Screenshot of it working
- [x] Pushed to its own repo: [Hammad-Amer/Chatbot](https://github.com/Hammad-Amer/Chatbot)

## Folder layout

```
DAY_1/
  LLMs/            notes + hands-on notebook
  GenerativeAI/    notes
  AgenticAI/       notes + build-your-first-agent notebook + solutions
  Chatbot/         the chatbot (links to its own repo)
requirements.txt   packages for the notebooks
.env.example       which API keys are needed (copy to .env and fill in)
```

## Run the notebooks

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # then paste your free Gemini / Groq keys into .env
jupyter notebook
```

To get the chatbot code too, clone with `git clone --recurse-submodules`.
