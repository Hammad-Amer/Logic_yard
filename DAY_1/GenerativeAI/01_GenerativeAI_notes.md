# Day 1 · Topic 2: Generative AI

> **How to use this file** (≈ 35–45 min)
> 1. **§1 Foundations refresher** is quick. It reactivates what you studied before (NNs, CNNs, RNNs, encoders, embeddings). Skim what's solid, slow down on what's vague.
> 2. **§2–§6 are the core.** How machines *generate*: the model families, how text-to-image actually works, multimodality.
> 3. **§7–§10 are the engineer's view.** How to adapt, control, evaluate, and deploy GenAI responsibly. This is what interviews and your daily work focus on.
> 4. No notebook this time. Instead, **§12 has 5 interactive browser tools** (10 min each) that replace one. Do at least two.
>
> Builds on Topic 1 (`../LLMs/01_LLMs_notes.md`). LLMs are **one branch** of Generative AI; here we zoom out.

---

## 0. The map

```
Artificial Intelligence ── any technique making machines act "intelligently" (incl. rules, search)
 └─ Machine Learning ──── learn patterns from data instead of hand-coding rules
     └─ Deep Learning ─── ML with multi-layer neural networks
         ├─ Discriminative models ── classify / predict:   "is this spam?"  "what digit is this?"
         └─ Generative AI ────────── create NEW data:      text, images, audio, video, code, 3D, molecules
              ├─ LLMs (text, code) ← Topic 1
              ├─ Image / video generators (diffusion)
              ├─ Audio / speech / music
              └─ Multimodal models (any → any)
```

**Foundation model** = a huge model pre-trained on broad data, then adapted to many tasks (Gemini, GPT, Claude, Llama, Stable Diffusion). Generative AI *today* mostly means "building on foundation models", not training models from scratch.

---

## 1. Foundations refresher (fast)

### 1.1 Neural network in five lines
- A network is a **parameterized function** `ŷ = f(x; θ)`: layers of `activation(W·x + b)`.
- **Loss** `L(ŷ, y)` measures how wrong it is.
- **Backpropagation** computes `∂L/∂θ` (chain rule through the layers).
- **Gradient descent** (in practice Adam/AdamW) nudges `θ` downhill: `θ ← θ − η·∇L`.
- Repeat over millions of batches. *Everything below is just a different architecture and a different loss on top of this loop.*

### 1.2 The architectures, and what each one "assumes"
| Architecture | Core idea | Built-in assumption (inductive bias) | Weakness | Role in GenAI today |
|---|---|---|---|---|
| **MLP** (fully connected) | Every input connects to every neuron | None | Huge, ignores structure | Small parts inside every model (the "feed-forward" block in transformers) |
| **CNN** | Small **filters/kernels** slide over the image; **weight sharing**; **pooling** downsamples; early layers detect edges → later layers detect textures → parts → objects | **Locality + translation invariance**: nearby pixels relate; a cat is a cat anywhere | Struggles with long-range relations | The **U-Net** inside diffusion models; VAE image encoders/decoders; GAN generators |
| **RNN / LSTM / GRU** | Process a sequence step by step, carrying a **hidden state** | Order matters; the past is summarized in one vector | **Sequential** (no parallel training); vanishing gradients; forgets long contexts | Mostly replaced by transformers (ideas live on in *state-space models* like Mamba) |
| **Transformer** | **Self-attention**: every token looks at every other token directly | Almost none, so it learns structure from data | Attention cost grows **O(n²)** with sequence length | **Everything**: LLMs, vision (ViT), diffusion (DiT), audio, video, multimodal |

> 🔑 **Why transformers won:** they train **in parallel** on GPUs (unlike RNNs) and **scale predictably**: more data + more parameters + more compute ⇒ better models (the *scaling laws*). Weak inductive bias is a disadvantage on small data and a huge advantage on internet-scale data.

### 1.3 Embeddings and latent space: *the* key idea of GenAI
- An **embedding** is a dense vector representing something (word, sentence, image, user) so that **similar things are close together**.
- `king − man + woman ≈ queen` (word2vec). Directions in the space carry meaning.
- A **latent space** is the compressed internal space a model learns. *Latent* = hidden.
- **Generation = picking a point in latent space and decoding it.** Interpolating between two points gives a smooth "morph" (face A → face B).
- **Similarity** between embeddings is usually **cosine similarity**. Remember this: it's the engine of **RAG** (Topic 4).

### 1.4 Encoders and decoders
```
            ENCODER                          DECODER
 input  ──► [compress / understand] ──► z ──► [expand / generate] ──► output
 (image,                         (latent vector,                (image, text,
  text)                           embedding)                     audio...)
```
- **Encoder:** data → representation (understanding). **Decoder:** representation → data (generation).
- **Autoencoder:** train encoder + decoder to *reconstruct the input* through a narrow bottleneck `z`. The bottleneck forces `z` to capture essentials. Used for compression, denoising, anomaly detection.
- The plain autoencoder **isn't a good generator**: its latent space has "holes". Pick a random `z` and you decode garbage. Fixing that is the VAE (§3.1).

---

## 2. Discriminative vs generative: the actual difference

| | Discriminative | Generative |
|---|---|---|
| Learns | `P(y | x)`: the **boundary** between classes | `P(x)` or `P(x | condition)`: the **data distribution itself** |
| Question | "Is this image a cat?" | "What do cat images look like? Make me a new one." |
| Output | Label / number | New sample (image, text, audio…) |
| Examples | Logistic regression, ResNet classifier, BERT classifier | GPT, Gemini, Stable Diffusion, GANs, VAEs |

- **Generating = sampling from the learned distribution.** That's why outputs vary (temperature in LLMs, random seed in image models).
- **Conditional generation:** `P(x | condition)`. The **prompt is the condition**: text → image, image → caption, audio → transcript.
- Learning `P(x)` over images (millions of pixel dimensions) is *astronomically* harder than learning a class boundary. Each model family below is a different trick to make it tractable.

---

## 3. The model families: how machines generate

### 3.1 VAE: Variational Autoencoder (2013)
- The encoder outputs a **distribution** (mean μ, variance σ²) instead of a single point `z`. We sample `z ~ N(μ, σ²)` and decode.
- Loss = **reconstruction loss** + **KL divergence** (pushes the latent space toward a smooth standard normal, so there are **no holes**).
- **Reparameterization trick:** `z = μ + σ·ε, ε ~ N(0,1)` makes sampling differentiable for backprop.
- ✅ Smooth, structured latent space; stable training. ❌ Blurry outputs.
- 📍 **Still everywhere:** Stable Diffusion uses a VAE to compress a 512×512×3 image into a ~64×64×4 latent. Diffusion happens in that small space (§3.4).

### 3.2 GAN: Generative Adversarial Network (2014)
```
 random noise z ─► GENERATOR ─► fake image ─┐
                                            ├─► DISCRIMINATOR ─► "real or fake?"
             real images from dataset ──────┘
```
- Two networks in a **minimax game**: the generator tries to fool the discriminator, and the discriminator tries to catch fakes. Both improve until fakes look real.
- ✅ **Sharp**, realistic images; **fast**: one forward pass per image. (StyleGAN → *thispersondoesnotexist.com*)
- ❌ **Unstable training** (the two networks must stay balanced). ❌ **Mode collapse**: the generator finds a few outputs that work and only produces those (low diversity). ❌ Hard to condition on rich text.
- 📍 Largely **displaced by diffusion** for text-to-image. The adversarial idea survives in super-resolution, in fast "distilled" diffusion samplers, and in the discriminator losses used to train image tokenizers.

### 3.3 Autoregressive models (2017+, the LLM family)
- Factor the distribution as a chain: `P(x) = P(x₁) · P(x₂|x₁) · P(x₃|x₁,x₂) · …` and predict **one token at a time**. That's Topic 1.
- Works for **anything you can tokenize**: text, code, **image patches/tokens**, **audio tokens** (neural codecs), even actions.
- ✅ Exact likelihood, scales beautifully, one architecture for everything. ❌ **Slow to generate** (sequential), and errors compound.

### 3.4 Diffusion models (2020+, images, video, audio)
**The idea:** destroying data is easy. Learn to **undo** the destruction.
```
 FORWARD (fixed, no learning):   image ─► +noise ─► +noise ─► … ─► pure noise      (T steps, e.g. 1000)
 REVERSE (learned):              pure noise ─► denoise ─► denoise ─► … ─► new image (e.g. 20–50 steps)
```
- **Training:** take a real image, add a random amount of noise (timestep `t`), and train a network to **predict the noise** that was added. The loss is plain MSE. Stable and simple (unlike GANs).
- **Generation:** start from pure random noise, and repeatedly subtract the predicted noise. A new image "emerges".
- **The network:** traditionally a **U-Net** (a CNN encoder-decoder with skip connections, §1.2). Newer models use a **Diffusion Transformer (DiT)**, which scales better.
- **Latent diffusion** (Stable Diffusion, 2022): run diffusion in the **VAE's small latent space** instead of on pixels. ~50× cheaper, which made it runnable on consumer GPUs.
- **Text conditioning:** the prompt goes through a **text encoder** (CLIP or T5, §5). Its embeddings are injected into the denoiser via **cross-attention** (image features = queries, text embeddings = keys/values).
- **Classifier-free guidance (CFG):** predict noise *with* and *without* the prompt and push further in the prompt's direction. The **guidance scale** knob = "how strictly to follow the prompt" (too high → oversaturated, artifacts).
- **Video** = diffusion over a **space-time** block of frames (typically DiT on spacetime patches). **Flow matching / rectified flow** is the newer, faster variant of the same idea, used by many recent image and video models.
- ✅ Best quality **and** diversity, stable training, very controllable. ❌ **Slow**: many denoising steps (mitigated by distillation down to 1–4 steps).

### 3.5 Side-by-side (memorize this table)
| | VAE | GAN | Autoregressive | Diffusion |
|---|---|---|---|---|
| Core trick | Encode → distribution → decode | Generator vs discriminator | Predict next token | Learn to remove noise |
| Output quality | Blurry | Sharp | Excellent (text) | Excellent (images/video) |
| Diversity | Good | ❌ Mode collapse | Good | Excellent |
| Training | Stable | ❌ Unstable | Stable | Stable |
| Generation speed | Fast (1 pass) | Fast (1 pass) | Slow (token by token) | Slow (many steps) |
| Dominant use today | Compressor inside diffusion | Niche / speed tricks | **Text, code, chat** | **Images, video, audio** |

> **Mental shortcut:** *Text → autoregressive transformers. Pixels → diffusion (in a VAE latent, with a transformer denoiser).* The two families are converging: some image generators are autoregressive, and diffusion language models exist.

---

## 4. Transformer variants: encoder, decoder, or both?
You know attention. Here's how the *shape* of a transformer decides what it's good at:

| Type | Attention | Training objective | Famous models | Use it for |
|---|---|---|---|---|
| **Encoder-only** | Bidirectional (sees whole input) | **Masked LM**: fill in `[MASK]` | **BERT**, RoBERTa, modern **embedding models** | Understanding: classification, NER, **embeddings for search/RAG** |
| **Decoder-only** | **Causal** (sees only the past) | Next-token prediction | **GPT**, Gemini, Claude, Llama, gpt-oss | **Generation**: chat, code, reasoning. *All modern LLMs* |
| **Encoder-decoder** | Encoder bidirectional + decoder causal with **cross-attention** to encoder | Sequence → sequence | Original Transformer (2017), **T5**, BART, **Whisper** | Translation, summarization, speech-to-text |

**Why decoder-only won for LLMs:** one simple objective, trivially scalable on raw text, and every task can be phrased as "continue this text". Encoder-only models remain *the* workhorse for **embeddings** (you'll use one for RAG).

---

## 5. Multimodality: connecting text, images, audio

### 5.1 CLIP (2021): the bridge between words and pictures
- Two encoders (image + text) trained with **contrastive learning** on 400M (image, caption) pairs: pull matching pairs **together** in a shared embedding space and push non-matching pairs apart.
- Result: **text and images live in the same vector space**, so `embed("a photo of a dog") ≈ embed(🐶 image)`.
- Unlocks: **zero-shot classification**, **text-to-image search**, and the **text conditioning for diffusion** (§3.4).

### 5.2 Vision-language models (VLMs) and native multimodality
- **Adapter style** (LLaVA-like): an image encoder (ViT/CLIP) turns an image into vectors → a small projection maps them into "**visual tokens**" → they're fed to an LLM alongside text tokens.
- **Native multimodal** (Gemini, GPT-4o onward): trained from the start on interleaved text, images, audio, and video, and can often **output** several modalities too.
- **Everything becomes tokens.** Images → patch tokens, audio → codec tokens, video → spacetime patches. That's why one transformer can handle it all.

### 5.3 Audio and speech
- **ASR** (speech → text): Whisper (encoder-decoder transformer).
- **TTS** (text → speech) and **voice cloning**: autoregressive over audio tokens and/or diffusion (ElevenLabs etc.).
- **Music:** Suno, Udio-style models. **Real-time voice agents** (Gemini Live, OpenAI Realtime) do speech in → speech out with low latency.

---

## 6. The GenAI landscape (Dec 2026: names change fast, concepts don't)

| Modality | Closed / API | Open-weight |
|---|---|---|
| **Text / code** | Gemini, GPT, Claude, Grok | gpt-oss, Llama, Qwen, DeepSeek, Mistral, Gemma |
| **Image** | Gemini image models ("Nano Banana"), OpenAI image models, Midjourney, Imagen | Stable Diffusion, FLUX |
| **Video** | Veo (Google), Sora (OpenAI), Runway, Kling | Wan, HunyuanVideo-style models |
| **Speech / audio** | ElevenLabs, Gemini Live, OpenAI Realtime | Whisper, various TTS |
| **Embeddings** | Gemini embedding, OpenAI embeddings, Voyage, Cohere | BGE, E5, Nomic, sentence-transformers |
| **Coding agents** | Claude Code, Codex, Copilot, Cursor, Gemini CLI | open agent frameworks |

> With your free Gemini key you can already try **image generation and image understanding** in **AI Studio** (aistudio.google.com). That's a nice 5-minute experiment after reading §3.4.

---

## 7. Adapting a foundation model: the engineer's ladder
**Rule: climb only as high as you need.** Each step up costs more time, money, and data.

| Step | What you change | Cost | Use when |
|---|---|---|---|
| **1. Prompt engineering** | The input text (instructions, examples, format) | ~0 | **Always start here.** Fixes most problems |
| **2. Few-shot / structured output** | Add examples; force JSON schema | ~0 | Consistent format/style (today's JSON task) |
| **3. RAG** | Inject **retrieved documents** into the prompt | Low–medium | Model lacks **knowledge** (private docs, fresh data); need citations |
| **4. Tools / agents** | Let the model **call functions/APIs** | Medium | Model must **act** or fetch live data (Topic 3) |
| **5. Fine-tuning** (usually **LoRA / PEFT**) | Model **weights** (a small adapter) | Medium–high | Model lacks a **behaviour/style/skill**, needs a fixed format at scale, or you need a smaller, cheaper model to match a big one |
| **6. Pre-train from scratch** | Everything | 💸💸💸 millions | Almost never you |

- **RAG vs fine-tuning:** **RAG adds knowledge; fine-tuning changes behaviour.** Don't fine-tune to teach facts (it's expensive, goes stale, and still hallucinates).
- **LoRA (Low-Rank Adaptation):** freeze the model and train tiny low-rank matrices added to weight layers. ~0.1–1% of the parameters, so fine-tuning fits on a single GPU. Also used for image models ("a LoRA for my art style").
- **Distillation:** train a small "student" model to imitate a big "teacher". This is how most fast/cheap "flash/mini/lite" models are made.
- **Quantization:** store weights in 8/4-bit instead of 16/32-bit. Much smaller and faster with a small quality loss. It's how people run open models on laptops (GGUF, Ollama).

---

## 8. Controlling generation: the knobs you'll actually touch

**Text (from Topic 1):** system prompt, temperature, top-p, max tokens, thinking level, **structured output (JSON schema)**, stop sequences.

**Images (diffusion):**
| Knob | Effect |
|---|---|
| **Prompt / negative prompt** | What to include / what to avoid ("blurry, extra fingers") |
| **Steps** | More denoising steps = more detail, slower (20–50 typical) |
| **Guidance scale (CFG)** | Prompt adherence vs naturalness (~5–8 typical) |
| **Seed** | Same seed + same settings = same image. *Reproducibility* |
| **Resolution / aspect ratio** | Composition |
| **img2img + strength** | Start from your image with partial noise (low strength = small edits) |
| **Inpainting / outpainting** | Regenerate only a masked region / extend the canvas |
| **ControlNet** | Condition on a pose skeleton, edge map, or depth map for precise layout |
| **LoRA** | Plug in a learned style/character |

Modern API image models (Gemini, OpenAI) hide most of these. You mostly control them with **natural language editing** ("make the sky purple, keep everything else"). The knobs still exist in open models (Stable Diffusion/FLUX via ComfyUI).

---

## 9. Evaluating GenAI: harder than accuracy
There's no single "correct" output, so evaluation is multi-angle:
- **Benchmarks** (text): MMLU (knowledge), GPQA (hard science), SWE-bench (coding), HumanEval, LMArena (human preference Elo). Useful but **gameable** and may be contaminated by training data.
- **Images:** **FID** (distribution distance between real and generated features; lower is better), **CLIP score** (prompt-image alignment), human preference.
- **In your own apps (what matters most):** build a small **eval set** of real inputs + expected properties, and check with code (valid JSON? contains X?) + **LLM-as-a-judge** (a model grades outputs against a rubric) + human spot checks. *"Vibes" don't count as evaluation.*

---

## 10. Risks and responsible GenAI
| Risk | Example | Mitigation |
|---|---|---|
| **Hallucination** | Fake citations, wrong facts | RAG, grounding, citations, evals |
| **Bias** | Stereotyped images/text from biased training data | Diverse data, testing, human review |
| **Deepfakes / misuse** | Fake voices for scams, fake images | **Watermarking** (Google **SynthID**), provenance metadata (**C2PA**), policies |
| **Copyright / IP** | Training on copyrighted work; outputs resembling it | Licensed data, provider indemnities, legal review |
| **Privacy / data leakage** | Pasting secrets or customer data into a chatbot | Data policies, enterprise tiers, redaction, never commit keys |
| **Prompt injection** | Hidden instructions in a webpage/doc hijack your agent | Treat model input as untrusted, least-privilege tools (critical for agents) |
| **Cost & energy** | Large-scale inference is expensive | Smaller/distilled models, caching, right-sizing |

---

## 11. How this connects to the rest of Day 1
```
 Generative AI (this topic: the whole field)
   └─ LLMs (Topic 1: the text branch, decoder-only transformers)
        ├─ + tools + a loop that decides what to do next ─────────► Agentic AI      (Topic 3)
        ├─ + embeddings (§1.3) + retrieval of your documents ─────► RAG             (Topic 4)
        ├─ wired into apps/workflows visually ────────────────────► n8n             (Topic 5)
        └─ packaged as a personal agent that acts for you ────────► OpenClaw        (Topic 6)
                                 ... and all of it ───────────────► your chatbot    (build task)
```

---

## 12. Hands-on without a notebook: interactive tools (≈ 10 min each)
Do at least **two**. They make §1 and §3 concrete faster than code would.

| Tool | What to do there | Reinforces |
|---|---|---|
| **CNN Explainer**: <https://poloclub.github.io/cnn-explainer/> | Click a neuron; watch the filter slide and feature maps form | §1.2 CNNs |
| **Embedding Projector**: <https://projector.tensorflow.org/> | Search a word (e.g. "king") and see its nearest neighbours in 3D | §1.3 embeddings |
| **GAN Lab**: <https://poloclub.github.io/ganlab/> | Train a GAN live in the browser; watch generator vs discriminator (and sometimes mode collapse) | §3.2 GANs |
| **Diffusion Explainer**: <https://poloclub.github.io/diffusion-explainer/> | Change the prompt, guidance scale, and seed; watch the denoising steps of Stable Diffusion | §3.4, §8 |
| **Transformer Explainer**: <https://poloclub.github.io/transformer-explainer/> | Type a sentence; see attention and the next-token probabilities | §4 + Topic 1 |
| **Google AI Studio**: <https://aistudio.google.com> | Generate an image, then edit it with a follow-up instruction; upload a photo and ask questions about it | §5, §6 |

---

## 13. Videos (curated)
| Priority | Video | Length | Why |
|---|---|---|---|
| ⭐ Watch | **3Blue1Brown × Welch Labs: But how do AI images and videos actually work?** <https://www.youtube.com/watch?v=iv-5mZ_9CPY> | 37 min | The best visual explanation of **diffusion + CLIP + guidance**. Covers §3.4 and §5.1 deeply |
| Refresher | **3Blue1Brown: But what is a neural network?** <https://www.youtube.com/watch?v=aircAruvnKk> (and the rest of that series for backprop) | 18 min | Only if §1.1 felt shaky |
| Refresher | **3Blue1Brown: But what is a convolution?** <https://www.youtube.com/watch?v=KuXjwB4LzSA> | 23 min | Only if the CNN row in §1.2 felt vague |
| Already done | Karpathy, *Intro to LLMs* (from Topic 1) | – | Covers §7's training/adaptation story for text |

The interactive tools in §12 are worth more than additional videos here.

---

## 14. Self-check: explain these out loud
1. Discriminative vs generative: what does each learn, in probability terms? Why is generative harder?
2. What's an embedding / latent space, and why does "similar = close" matter for both generation and RAG?
3. Why is a plain autoencoder a poor generator, and what two changes make a VAE work?
4. Explain a GAN's training in two sentences. What is mode collapse?
5. Walk through how a diffusion model is **trained** and how it **generates**. What does "latent" diffusion add?
6. How does a text prompt actually steer an image model? (CLIP/T5 → cross-attention → guidance scale)
7. Encoder-only vs decoder-only vs encoder-decoder: one model and one use case each.
8. What did CLIP make possible?
9. Your company's bot gives wrong answers about internal HR policies. RAG or fine-tuning? Why?
10. What are LoRA, distillation, and quantization, in one sentence each?
11. Name three GenAI risks and a mitigation for each.
12. Why did transformers replace RNNs, and why did diffusion largely replace GANs?

---

## 15. Mini-glossary
**Foundation model**: large pre-trained model adapted to many tasks. **Latent space**: learned compressed representation. **Embedding**: vector where similar things are close. **Autoencoder / VAE**: encode-decode reconstruction; VAE adds a probabilistic, smooth latent. **GAN**: generator vs discriminator game. **Mode collapse**: GAN produces little variety. **Diffusion**: generate by iteratively denoising random noise. **U-Net / DiT**: CNN / transformer denoiser backbones. **Latent diffusion**: diffusion inside a VAE latent. **CFG (guidance scale)**: how strongly to follow the prompt. **Cross-attention**: one sequence (image) attending to another (text). **CLIP**: contrastively trained shared text-image space. **VLM**: vision-language model. **Multimodal**: handles several data types. **LoRA / PEFT**: cheap fine-tuning via small adapters. **Distillation**: small model imitates a big one. **Quantization**: lower-precision weights for speed and size. **FID**: image-quality metric. **LLM-as-a-judge**: model grades outputs. **SynthID / C2PA**: watermarking / provenance standards.
