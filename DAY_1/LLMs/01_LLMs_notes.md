# Day 1 · Topic 1: Large Language Models (LLMs)

> **How to use this file**
> 1. Read this file (about 20–25 min). Skim the parts you already know.
> 2. Open `02_llms_hands_on.ipynb` and run it top to bottom (60–90 min). This is where the learning happens.
> 3. Answer the **self-check questions** at the end out loud. You will be asked to *explain*, not just show code.
>
> You already know transformers, attention, system prompts, temperature, and statelessness.
> This file won't re-teach those in depth. It connects them to **what you'll actually touch when calling an API**.

---

## 0. Where this fits in today's task

| Today's task | What you need from this topic |
|---|---|
| Research LLMs | This whole file |
| Build a chatbot with an LLM API | §6 (API call anatomy), §5 (messages and roles) |
| Prompt engineering / summarization / JSON | §3 (sampling), §5 (system prompt) |
| Conversation history | §4 (statelessness: *you* resend the history) |
| Error handling | §8 (rate limits, 429s, finish reasons) |

---

## 1. The one-sentence definition

> **An LLM is a function: text in → a probability for every possible next token. Pick one, append it, repeat.**

That's it. Everything else is built *around* that loop: chat, "thinking", JSON mode, agents, RAG.

```
"The capital of France is"  ──►  [ LLM ]  ──►   " Paris"  62%
                                               " a"      9%
                                               " the"    6%
                                               ...  (~200,000 options)
          pick one → append → feed back in → repeat until a stop token
```

This is called **autoregressive generation**. Two consequences matter in practice:
- **Output is generated one token at a time.** That's why **streaming** exists and why output tokens cost more than input tokens.
- **The model never "looks something up".** It produces *plausible* continuations. Plausible usually means correct, but not always (→ hallucination, §7).

---

## 2. Tokens: the unit of everything

LLMs don't see characters or words. They see **tokens**, chunks of text from a fixed vocabulary (~100k–250k entries) built by an algorithm called **BPE** (Byte-Pair Encoding).

```
"Tokenization is unbelievable!"  →  ["Token", "ization", " is", " unbel", "ievable", "!"]
```

**Rules of thumb (English):** 1 token ≈ 4 characters ≈ ¾ of a word. 1,000 tokens ≈ 750 words.

**Why you care:**
| Thing | Measured in tokens |
|---|---|
| Price | $ per **million** tokens (input and output priced separately) |
| Context window | max tokens the model can see at once (input + output) |
| `max_tokens` limit | max tokens it may *generate* |
| Rate limits | TPM = tokens per minute |

**Classic weirdness explained by tokens:**
- "How many r's in *strawberry*?" fails because the model sees `str` `aw` `berry`, not letters.
- Non-English text (Urdu, Arabic, Hindi…) and code often use **2–4× more tokens** for the same meaning, so they cost more and fill the context faster.
- Numbers are split oddly (`12345` → `123` `45`), which is part of why LLMs are bad at arithmetic.

🔧 *Notebook Part A1:* tokenize your own sentences and see this happen.
🌐 Play: <https://tiktokenizer.vercel.app>

---

## 3. How the next token is chosen (sampling)

The model outputs a score (**logit**) for every token → **softmax** turns them into probabilities → we **sample** one.
The knobs you set in an API call change *how we sample*, not the model itself:

| Parameter | What it does | Typical use |
|---|---|---|
| `temperature` | Divides logits before softmax. **Low (0–0.3)** = sharp, predictable. **High (1–1.5)** = flat, creative, more random | 0–0.3 for extraction/JSON/code; 0.7–1 for chat/creative |
| `top_p` (nucleus) | Only sample from the smallest set of tokens whose probabilities add up to *p* | Usually leave default. Tune temperature **or** top_p, not both |
| `top_k` | Only sample from the *k* most likely tokens | Some providers only (e.g. Gemini) |
| `max_tokens` / `max_output_tokens` | Hard cap on generated tokens. Output is **cut off mid-sentence** when hit | Always set one, for cost control |
| `stop` | Strings that end generation early | Niche |

**Gotchas:**
- `temperature=0` ≠ perfectly deterministic. It's *mostly* repeatable, but GPU math and batching cause small differences.
- **Reasoning/thinking models** (§5.3) often ignore or restrict temperature. That's normal.
- The trend: **current Claude models don't accept `temperature`/`top_p`/`top_k` at all** (you steer them with the prompt and an *effort*/*thinking* setting), and Google recommends leaving **Gemini 3** at its default temperature of 1.0. Sampling knobs still matter for open models (Groq) and for understanding *why* outputs vary.

🔧 *Notebook Part A3 (offline math) + B3 (real API):* watch temperature reshape a distribution.

---

## 4. Context window and statelessness: the chat illusion

You know the API is stateless. Here is what that means **for your chatbot code**:

```
Turn 1  you send: [system, user1]                              → model replies a1
Turn 2  you send: [system, user1, a1, user2]                   → model replies a2
Turn 3  you send: [system, user1, a1, user2, a2, user3]        → model replies a3
                   └───────── YOU store and resend all of this every time ─────────┘
```

- The "memory" in ChatGPT is just **your code (or theirs) resending the history**.
- Every turn you **pay again for all previous tokens**. Long chats get slower and pricier.
- When history exceeds the **context window** (e.g. 128k–1M+ tokens), you must **trim** (drop old turns), **summarize** old turns, or **retrieve** only relevant bits (→ that's RAG, a later topic).
- Models also pay *less attention* to the middle of very long contexts ("lost in the middle"). Bigger context ≠ better recall.

🔧 *Notebook Part B5:* prove the model forgets, then fix it by resending history.

---

## 5. How an LLM is made (and why it behaves like it does)

### 5.1 The three training stages
| Stage | Data | Result |
|---|---|---|
| **1. Pre-training** | Trillions of tokens of internet, books, code | **Base model**: a "document completer". Ask it a question and it might continue with *more questions*. |
| **2. Instruction tuning (SFT)** | Thousands of human-written *(instruction → good answer)* pairs | **Instruct/chat model**: answers like an assistant |
| **3. Preference tuning (RLHF / RL)** | Humans or AI rank answers; RL on verifiable tasks (math, code) | Helpful, safer, and (for reasoning models) "thinks" before answering |

Every model you call through an API is a stage 2/3 model. The **knowledge cutoff** is when stage 1 data ended. The model knows nothing after it unless you put it in the prompt (or give it a search tool).

### 5.2 Message roles
Every chat API uses the same idea, with slightly different spelling:

| Role | Meaning |
|---|---|
| `system` | Instructions/persona that apply to the whole conversation. Highest priority. |
| `user` | The human's turn |
| `assistant` (Gemini calls it `model`) | The model's previous replies. **You** put these back in for history |
| `tool` | Results of function calls (agents topic, later) |

| Provider | Where the system prompt goes | Assistant role name |
|---|---|---|
| OpenAI / Groq | first message `{"role": "system", ...}` | `assistant` |
| Gemini (`google-genai`) | `config.system_instruction` | `model` |
| Claude (`anthropic`) | top-level `system=` parameter | `assistant` |

### 5.3 Reasoning ("thinking") models
Newer models generate hidden **thinking tokens** before the visible answer (chain-of-thought trained with RL).
- Much better at math, code, multi-step logic. Slower and pricier.
- **Thinking tokens are billed as output and count against `max_tokens`.** Set `max_tokens` too low and you can get an **empty answer**, because the budget was spent thinking. This trips up everyone once.
- Controls: Gemini 3 → `thinking_level` (`minimal`/`low`/`medium`/`high`); Groq `gpt-oss` and OpenAI → `reasoning_effort`; Claude → `thinking` / effort.
- For a simple chatbot, use **low** thinking. Save high thinking for hard problems.

🔧 *Notebook Part B7.*

---

## 6. Anatomy of an API call

**Request** = model + messages + config (temperature, max tokens, …)
**Response** = text + **finish reason** + **usage** (token counts)

```python
# Gemini (google-genai SDK): your default today
from google import genai
from google.genai import types

client = genai.Client()   # reads GEMINI_API_KEY from env
resp = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain tokens in one sentence.",
    config=types.GenerateContentConfig(
        system_instruction="You are a concise tutor.",
        temperature=0.3,
        max_output_tokens=200,
    ),
)
print(resp.text)
print(resp.usage_metadata)              # prompt / output / thinking tokens
print(resp.candidates[0].finish_reason) # STOP = finished, MAX_TOKENS = cut off
```

```python
# Groq / OpenAI style: the "Chat Completions" shape most of the industry copies
from groq import Groq
client = Groq()           # reads GROQ_API_KEY
resp = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {"role": "system", "content": "You are a concise tutor."},
        {"role": "user",   "content": "Explain tokens in one sentence."},
    ],
    temperature=0.3,
    max_tokens=300,
)
print(resp.choices[0].message.content)
print(resp.choices[0].finish_reason)  # "stop" or "length"
print(resp.usage)
```

**Finish reasons to always check:**
| Meaning | OpenAI/Groq | Gemini | Claude |
|---|---|---|---|
| Finished normally | `stop` | `STOP` | `end_turn` |
| Hit max tokens (truncated!) | `length` | `MAX_TOKENS` | `max_tokens` |
| Blocked by safety filter | `content_filter` | `SAFETY` | `refusal` |

> 💡 **Pro tip:** the OpenAI request shape is so common that **Groq, Gemini, and many others offer OpenAI-compatible endpoints**. You can call them with the `openai` SDK by changing `base_url`. The notebook shows this. It's how many apps support many providers with one code path.

---

## 7. Limitations (and the topics that exist to fix them)

| Limitation | Why it happens | Fix (later topics) |
|---|---|---|
| **Hallucination**: confident, fluent, wrong | It predicts *plausible* text, not *true* text | **RAG** (give it sources), ask for citations, lower temperature |
| **Knowledge cutoff** | Training data stops at a date | RAG / web search tools |
| **Can't act** (send email, query DB) | It only outputs text | **Tool calling → Agentic AI**, **n8n** workflows |
| Bad at exact math / counting | Tokens, not digits; no calculator | Give it a code/calculator tool |
| Prompt-sensitive, non-deterministic | Sampling + training quirks | Prompt engineering, low temp, structured (JSON) output, evals |
| Forgets between calls | Stateless | You manage history (today's task) |

Keep this table in mind. **Most of "AI engineering" is building around these six rows.**

---

## 8. Model landscape, keys, limits, and money

### 8.1 Model makers vs. inference providers
- **Closed models** (weights secret, API only): Google **Gemini**, OpenAI **GPT**, Anthropic **Claude**.
- **Open-weight models** (download and run anywhere): OpenAI **gpt-oss**, Meta **Llama**, Google **Gemma**, **Qwen**, **DeepSeek**, **Mistral**.
- **Inference providers** run open models for you: **Groq**, Together, Fireworks, OpenRouter…

> ⚠️ **Groq ≠ Grok.** **Groq** (with a *q*) is a chip/cloud company whose LPU hardware runs open models *very* fast. **Grok** (with a *k*) is xAI's model. Interviewers like this one.

### 8.2 What you'll use (as of Dec 2026; model names change often!)

| Provider | Key in `.env` | Cost | Models for this course |
|---|---|---|---|
| **Gemini** | `GEMINI_API_KEY` | Free tier | `gemini-3.5-flash-lite` (default: fast, minimal thinking), `gemini-3.6-flash`, `gemini-3.8-flash` (smarter) |
| **Groq** | `GROQ_API_KEY` | Free, no card | `openai/gpt-oss-20b` (fast), `openai/gpt-oss-120b` (smarter) |
| OpenAI | `OPENAI_API_KEY` | Paid | look-only today |
| Claude | `ANTHROPIC_API_KEY` | Paid | look-only today (`claude-haiku-5-5` is the cheap one) |

- `gemini-2.5-flash` / `2.5-pro` were **shut down on Dec 1, 2026**, and Groq retired its Llama models in 2026. Older tutorials use these names, so expect `404 model not found`. The notebook has a **"list available models"** cell. Use it whenever a model name fails.
- Pro models (`gemini-3.1-pro`, `gemini-4-*`) are **not** on the free tier.

### 8.3 Rate limits and errors
Free tiers limit **RPM** (requests/min), **RPD** (requests/day, Gemini resets at midnight Pacific), and **TPM** (tokens/min).
Exceed them → HTTP **429 "Resource exhausted / Too many requests"**. Wait and retry with **exponential backoff** (1s, 2s, 4s…).
Gemini limits are **per Google Cloud project**, not per key: making 5 keys doesn't help. See your live limits in AI Studio.
**Tip:** use **Groq** for experiments you run many times (temperature loops) and save Gemini requests.

| HTTP code | Meaning | What your code should do |
|---|---|---|
| 400 | Bad request (bad param, bad model name) | Fix code; don't retry |
| 401 / 403 | Bad / missing API key | Check `.env`; don't retry |
| 404 | Model not found / retired | Change model name |
| 429 | Rate limited / quota | **Retry with backoff** |
| 500 / 503 | Provider overloaded | **Retry with backoff** |

### 8.4 Cost math (for when you use paid APIs)
`cost = input_tokens × input_price + output_tokens × output_price` (prices per 1M tokens; **output is ~4–8× pricier**).
Example: 2,000-token prompt + 500-token answer at $0.50 / $3.00 per 1M → `0.001 + 0.0015 = $0.0025` per call.

---

## 9. Gotchas cheat-sheet (I promise you'll hit at least two)
1. **Empty response** from a thinking model → `max_tokens` too low; thinking ate the budget.
2. **Answer cut mid-sentence** → check `finish_reason`; raise `max_tokens`.
3. **`404 model not found`** → model retired; list models.
4. **`429`** → free-tier limit; slow down or switch to Groq.
5. **"It forgot what I said"** → you didn't resend history.
6. **Key not found** → `.env` not loaded, typo in variable name, or quotes/spaces around the value.
7. **Never** hard-code keys in notebooks you push to GitHub. `.env` is in `.gitignore` for this reason.

---

## 10. Videos (curated: you don't need all of them)

| Priority | Video | Length | Why |
|---|---|---|---|
| ⭐ Watch | **3Blue1Brown: Large Language Models explained briefly** <https://www.youtube.com/watch?v=LPZh9BOjkQs> | 8 min | Best 8-minute visual refresher of the whole pipeline |
| ⭐ Watch | **Andrej Karpathy: Intro to Large Language Models** <https://www.youtube.com/watch?v=zjkBMFhNj_g> | 1 h | *The* talk on what LLMs are, how they're trained, limitations, security. Watch at 1.25×. Covers §5 and §7 perfectly |
| Optional | **Andrej Karpathy: Deep Dive into LLMs like ChatGPT** <https://www.youtube.com/watch?v=7xTGNNLPyMI> | 3.5 h | Don't watch it all. Use the chapters for *tokenization*, *hallucinations*, and *thinking models* |
| Optional | **Andrej Karpathy: How I use LLMs** <https://www.youtube.com/watch?v=EWvNQjAaOHw> | 2 h | Practical, user-side. Skim |
| Optional | **3Blue1Brown: Transformers / Attention** <https://www.youtube.com/watch?v=wjZofJX0v4M> | 27 min | You know this already. Only if you want a refresher |

**Interactive (10 min each, highly recommended):**
- Tokenizer playground: <https://tiktokenizer.vercel.app>
- Transformer Explainer (run GPT-2 in your browser, play with temperature): <https://poloclub.github.io/transformer-explainer/>
- 3D LLM visualization: <https://bbycroft.net/llm>

**Docs you'll keep open today:**
- Gemini API: <https://ai.google.dev/gemini-api/docs> · Groq: <https://console.groq.com/docs> · OpenAI: <https://platform.openai.com/docs> · Claude: <https://docs.claude.com>

---

## 11. Self-check: can you explain these without notes?
1. What does an LLM *actually* output at each step? What turns that into text?
2. Why do output tokens cost more than input tokens? Why does streaming exist?
3. What does temperature do mathematically? When would you use 0 vs 1?
4. Your chatbot "forgot" the user's name. Why, and how do you fix it? What's the cost of the fix as the chat grows?
5. What's the difference between a base model and an instruct model?
6. A thinking model returned an empty string. What's the most likely cause?
7. Groq vs Gemini vs gpt-oss: which is a model, which is a company, which is a provider?
8. Name three LLM limitations and the technique that addresses each.
9. Your code gets a 429. What should it do? What about a 401?
10. Why might Urdu or Arabic text cost more than the same message in English?

---

## 12. Mini-glossary
**Token**: chunk of text the model reads/writes. **Context window**: max tokens visible at once. **Logits**: raw scores before softmax. **Temperature / top-p**: sampling controls. **Base vs instruct**: raw text predictor vs assistant-tuned. **RLHF**: reinforcement learning from human feedback. **Hallucination**: fluent but false output. **Knowledge cutoff**: end date of training data. **Inference**: running a trained model to produce output. **Open-weight**: model weights are downloadable. **Streaming**: receiving tokens as they're generated. **Finish reason**: why generation stopped. **Rate limit (RPM/RPD/TPM)**: provider usage caps. **Thinking tokens**: hidden reasoning tokens, billed as output.
