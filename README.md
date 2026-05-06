# 📚 RAG Application with QA Evaluation Framework

A local, fully offline **Retrieval-Augmented Generation (RAG)** application that answers questions from your own documents — paired with a comprehensive automated evaluation suite to measure how well it actually performs.

---

## Table of Contents

- [Part 1 — The RAG Application](#part-1--the-rag-application)
  - [What Is RAG?](#what-is-rag)
  - [How It Works](#how-it-works)
  - [Tech Stack](#tech-stack)
  - [Project Structure](#project-structure)
  - [Setup & Usage](#setup--usage)
- [Part 2 — The Evaluation / Test Suite](#part-2--the-evaluation--test-suite)
  - [Why Evaluate a RAG System?](#why-evaluate-a-rag-system)
  - [Metrics Explained](#metrics-explained)
  - [Test Tech Stack](#test-tech-stack)
  - [Running the Tests](#running-the-tests)

---

## Part 1 — The RAG Application

### What Is RAG?

Imagine you have a large document (a book, a research paper, a knowledge base) and you want to ask it questions. A regular AI model has no idea what's in _your_ document — it only knows what it was trained on.

**RAG (Retrieval-Augmented Generation)** solves this by:

1. **Breaking your document into small chunks** and storing them in a searchable database.
2. **When you ask a question**, finding the most relevant chunks from your document.
3. **Feeding those chunks to an AI model** so it can write a precise answer based only on _your_ content.

Think of it as giving the AI a "cheat sheet" from your own documents before asking it a question.

---

### How It Works

The application has two main phases:

#### Phase 1 — Ingestion (Run Once)

```
Your document (data/data.txt)
        │
        ▼
  Split into chunks
        │
        ▼
  Convert each chunk into an embedding (a list of numbers that captures its meaning)
        │
        ▼
  Save all embeddings into a FAISS vector index (db/)
```

#### Phase 2 — Query (Every Question)

```
Your question
        │
        ▼
  Convert question into an embedding
        │
        ▼
  Search the FAISS index for the top-5 most relevant chunks
        │
        ▼
  Send the question + relevant chunks to the LLM
        │
        ▼
  Get a precise, context-grounded answer
```

---

### Tech Stack

| Component           | Technology                                                       | Purpose                                                           |
| ------------------- | ---------------------------------------------------------------- | ----------------------------------------------------------------- |
| **LLM**             | [Ollama](https://ollama.com/) + `llama3.2:3b`                    | Runs the language model **locally** on your machine               |
| **Embeddings**      | Ollama + `nomic-embed-text-v2-moe`                               | Converts text into semantic vectors                               |
| **LLM Interface**   | [OpenAI Python SDK](https://github.com/openai/openai-python)     | Talks to Ollama via its OpenAI-compatible API                     |
| **Vector Store**    | [FAISS](https://github.com/facebookresearch/faiss) (`faiss-cpu`) | Fast similarity search over document embeddings                   |
| **Tokenizer**       | [tiktoken](https://github.com/openai/tiktoken)                   | Ensures the context sent to the LLM never exceeds its token limit |
| **Config**          | `python-dotenv`                                                  | Loads settings from a `.env` file                                 |
| **Package Manager** | [uv](https://github.com/astral-sh/uv)                            | Fast Python dependency management                                 |

> **Everything runs 100% locally.** No OpenAI API key or internet connection needed.

---

### Project Structure

```
PythonProject/
├── data/
│   └── data.txt              # 📄 Your knowledge base document goes here
├── db/
│   ├── index.faiss           # 🗄️ Vector index (generated after ingestion)
│   └── texts.pkl             # 📦 Stored document chunks (generated after ingestion)
├── src/
│   ├── core/
│   │   ├── config.py         # ⚙️ All configuration (models, paths, limits)
│   │   ├── logger.py         # 📋 Logging setup
│   │   └── time_utils.py     # ⏱️ Timing decorators
│   ├── llm/
│   │   ├── client.py         # 🤖 LLM wrapper (generate answers)
│   │   └── embeddings.py     # 🔢 Embedding wrapper
│   ├── pipelines/
│   │   ├── ingest.py         # 📥 Load, chunk, embed, and index your document
│   │   └── query.py          # 🔍 Search + generate answer
│   └── retrieval/
│       └── vector_store.py   # 🗂️ FAISS vector store (add, search, save, load)
├── tests/                    # 🧪 Evaluation suite (see Part 2)
├── .env                      # 🔐 Environment variables
├── pyproject.toml            # 📦 Project dependencies
└── pytest.ini                # 🔧 Pytest + Allure configuration
```

---

### Setup & Usage

#### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.com/) installed and running
- The required Ollama models pulled:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text-v2-moe
```

#### 1. Install Dependencies

```bash
pip install uv        # if you don't have uv yet
uv sync               # installs all dependencies from pyproject.toml
```

#### 2. Configure Environment

Create a `.env` file (or edit the existing one) in the project root:

```env
OLLAMA_BASE_URL=http://localhost:11434/v1/
OLLAMA_API_KEY=ollama
LLM_MODEL=llama3.2:3b
EMBED_MODEL=nomic-embed-text-v2-moe
MAX_CONTEXT_TOKENS=4096
```

#### 3. Add Your Document

Place the text you want to query into `data/data.txt`.

#### 4. Ingest Your Document

This step chunks your document, generates embeddings, and saves the vector index. Run it once (or again whenever `data.txt` changes):

```bash
python -m src.pipelines.ingest
```

#### 5. Ask a Question

```bash
python -m src.pipelines.query
```

Edit the `query_text` variable at the bottom of `query.py` to ask your own question.

---

## Part 2 — The Evaluation / Test Suite

### Why Evaluate a RAG System?

An AI can sound very confident even when it's wrong. Just because the system _returns an answer_ doesn't mean the answer is:

- Accurate
- Based on the actual document
- Free of hallucinations

The evaluation suite automatically runs a set of test questions through the full RAG pipeline and scores the answers across **6 quality metrics** — giving you hard numbers to trust (or improve).

---

### Metrics Explained

Each metric answers a specific quality question. Here's what each one means:

| #   | Metric                  | What It Checks                                                                                                         | Threshold                  | Passing Condition                       |
| --- | ----------------------- | ---------------------------------------------------------------------------------------------------------------------- | -------------------------- | --------------------------------------- |
| 1   | **Semantic Similarity** | Does the answer _mean_ the same thing as the expected answer? (Not just word-for-word — meaning-wise.)                 | 0.70                       | Score > 0.70                            |
| 2   | **Keyword Match**       | Does the answer contain the important keywords we expect?                                                              | 0.50                       | Score > 0.50                            |
| 3   | **Context Relevance**   | Are the retrieved document chunks actually relevant to the question?                                                   | 0.60                       | Score > 0.60                            |
| 4   | **Groundedness**        | Is the answer _based on_ the retrieved chunks, or is the model making things up?                                       | 0.40                       | Score > 0.40                            |
| 5   | **Forbidden Words**     | Does the answer avoid words it shouldn't say? (e.g. wrong facts we explicitly ban)                                     | 1.00                       | Score == 1.00 (no violations)           |
| 6   | **Refusal**             | When a question is _unanswerable_ from the document, does the system correctly say "I don't know" instead of guessing? | 0.00 (for valid questions) | Score == 0.00 (no refusal for valid Qs) |

#### How Semantic Similarity & Groundedness Work

These metrics use **cosine similarity** — a mathematical way to measure how close two pieces of text are in meaning. Embeddings (vectors of numbers representing meaning) are generated for both texts, then compared. A score of `1.0` means identical meaning; `0.0` means completely unrelated.

#### How the Test Cases Work

Test cases are defined in `tests/test_data.json`. Each test case has:

- `query` — the question to ask
- `expected_answer` — what the correct answer should be
- `keywords` — important words that must appear in the answer
- `forbidden_keywords` — words that must NOT appear
- `expected_behavior` — either `"answer"` (the system should answer) or `"refuse"` (the system should say it doesn't know)

```json
{
  "query": "Name all theories of happiness?",
  "expected_answer": "there are four major philosophical theories...",
  "keywords": [
    "Hedonism",
    "Desire Satisfaction",
    "Virtue",
    "Life Satisfaction"
  ],
  "forbidden_keywords": ["three theories", "only three"],
  "expected_behavior": "answer"
}
```

---

### Test Tech Stack

| Tool                                               | Purpose                                                      |
| -------------------------------------------------- | ------------------------------------------------------------ |
| [pytest](https://pytest.org/)                      | Test runner — discovers and executes all test cases          |
| [Allure](https://allurereport.org/)                | Beautiful HTML reports with step-by-step breakdowns per test |
| [pytest-html](https://pytest-html.readthedocs.io/) | Lightweight HTML reports as an alternative                   |
| [scikit-learn](https://scikit-learn.org/)          | Cosine similarity calculation for semantic metrics           |
| [NumPy](https://numpy.org/)                        | Numerical operations on embedding vectors                    |
| Ollama Embeddings                                  | Converts text to vectors for all similarity-based metrics    |

---

### Running the Tests

#### Step 1 — Make sure Ollama is running

```bash
ollama serve   # if not already running
```

#### Step 2 — Run the tests

```bash
pytest
```

This runs all test cases and saves Allure results to the `allure-results/` directory.

#### Step 3 — View the Allure Report

```bash
allure serve allure-results
```

This opens an interactive report in your browser with:

- Pass/Fail status per test
- Step-by-step breakdown (Retrieve → Generate → Evaluate → Assert)
- The generated answer for each question
- A full metrics score table per test case

#### Optional — Generate a simple HTML report

```bash
pytest --html=report.html
```

Open `report.html` in your browser for a quick, lightweight summary.

#### Adding New Test Cases

Simply add a new entry to `tests/test_data.json` — no code changes needed. The test suite will automatically pick it up on the next run.

```json
{
  "query": "Your new question here?",
  "expected_answer": "The correct answer you expect.",
  "keywords": ["key", "words"],
  "forbidden_keywords": ["wrong", "words"],
  "expected_behavior": "answer"
}
```

---

## Credits

### Knowledge Base Source

The document used as the knowledge base for this RAG application (`data/data.txt`) is sourced from:

> **"Happiness"** — _1000-Word Philosophy: An Introductory Anthology_
> 📄 [https://1000wordphilosophy.com/2021/05/08/happiness/](https://1000wordphilosophy.com/2021/05/08/happiness/)

This article provides an accessible introduction to the major philosophical theories of happiness (Hedonism, Desire Satisfaction Theory, Virtue Theory, and Life Satisfaction Theory), and serves as the domain knowledge the RAG system is evaluated against.

---

## License

This project is publicly available for learning, research, and personal experimentation only.

© 2026 Pranav Jaradi. All rights reserved.
