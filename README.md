# CV RAG Search System

A Retrieval-Augmented Generation (RAG) system for searching and answering questions about CV/resumes.

The system:

- Reads CV PDF files
- Extracts text from PDFs
- Uses an LLM (OpenRouter) to normalize CVs into a standard structure
- Splits CV information into meaningful chunks
- Creates embeddings using Sentence Transformers
- Stores vectors in FAISS
- Retrieves relevant CV sections
- Uses an LLM to generate the final answer

---

# Project Structure

```
project/
│
├── cv/
│   ├── cv1.pdf
│   ├── cv2.pdf
│   └── cv3.pdf
│
├── data/
│   ├── cv.index
│   └── metadata.json
│
├── parser.py
├── normalizer.py
├── chunker.py
├── embedder.py
├── build_db.py
├── search.py
├── main.py
├── requirements.txt
└── README.md
```

---

# Requirements

## Python Version

Recommended:

```
Python 3.10+
```

Check your Python version:

```bash
python --version
```

---

# Installation

## 1. Create virtual environment

Windows:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

Linux / Mac:

```bash
python3 -m venv venv
```

Activate:

```bash
source venv/bin/activate
```

---

## 2. Install dependencies

Create a file:

```
requirements.txt
```

Add:

```
pypdf
faiss-cpu
numpy
fastembed
openai
python-dotenv
gradio
json-repair
```

Install:

```bash
pip install -r requirements.txt
```

---

# OpenRouter API Setup

The project uses OpenRouter as the LLM provider.

Create an API key from:

https://openrouter.ai/

---

Create a file:

```
.env
```

Add:

```env
OPENROUTER_API_KEY=your_api_key_here
```

Do not share this key publicly.

---

# Add CV Files

Put your PDF files inside:

```
cv/
```

Example:

```
cv/
│
├── ahmad.pdf
├── sara.pdf
└── mohamed.pdf
```

---

# Build Vector Database

Before searching, create the FAISS database.

Run:

```bash
python build_db.py
```

The program will:

1. Read all PDFs
2. Extract text
3. Normalize each CV using LLM
4. Create chunks
5. Generate embeddings
6. Save FAISS index

After completion:

```
data/
│
├── cv.index
└── metadata.json
```

will be created.

---

# Run Search

Start the application:

```bash
python main.py
```

Example:

```
CV Search Assistant

Ask a question:
```

Example questions:

```
Find candidates with Python and FastAPI experience
```

```
Who has experience with AWS?
```

```
Find a backend developer with Docker knowledge
```

---

# Run Web UI (Gradio)

Start the web interface:

```bash
python main_gradio.py
```

Then open:

```
http://localhost:7860
```

The UI has two tabs:

- Add CV: upload a PDF to add it to the database
- Search Candidates: ask questions about candidates

---

# Deploy on Render

1. Push this repository to GitHub.
2. In Render, create a new **Web Service** and connect the repo.
3. Set:
   - Build command: `pip install -r requirements.txt`
   - Start command: `python main_gradio.py`
4. Add environment variables:
   - `OPENROUTER_API_KEY` (your key)
   - `MODEL=google/gemma-4-26b-a4b-it:free`
5. Deploy. The free instance sleeps after inactivity, so the first request after a wake takes ~1 minute (the embedding model is re-downloaded).

A `render.yaml` blueprint is included for one-click setup.

---

# How It Works

```
PDF CVs

↓

PDF Text Extraction

↓

LLM Normalization

↓

Standard JSON CV

↓

Chunking

↓

Sentence Transformer Embeddings

↓

FAISS Vector Database

↓

User Question

↓

Similarity Search

↓

Relevant CV Sections

↓

LLM Final Answer
```

---

# Models Used

## Embedding Model

```
qdrant/bge-small-en-v1.5 (via fastembed, ONNX)
```

Purpose:

- Converts CV chunks into vectors
- Runs locally
- Lightweight and fast (no PyTorch required)


## LLM

Provided through:

```
OpenRouter API
```

Default model (free):

```
google/gemma-4-26b-a4b-it:free
```

Used for:

1. CV normalization
2. Final answer generation

---

# Troubleshooting

## FAISS installation error

Try:

```bash
pip install --upgrade pip
```

Then:

```bash
pip install faiss-cpu
```

---

## PDF text extraction returns empty

Some PDFs are scanned images.

Solution:

Use OCR:

- Tesseract
- PaddleOCR
- Azure Document Intelligence
- AWS Textract

---

## OpenRouter authentication error

Check:

```
.env
```

contains:

```env
OPENROUTER_API_KEY=xxxx
```

Restart the terminal after adding the key.

---

# Future Improvements

Possible upgrades:

- Add OCR support for scanned CVs
- Add reranking model
- Add skill normalization
- Add candidate ranking score
- Store vectors in ChromaDB / Pinecone / Weaviate
- Add filtering by:
  - years of experience
  - location
  - education
  - skills

---

# License

For educational and research purposes.