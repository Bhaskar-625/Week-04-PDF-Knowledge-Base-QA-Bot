# Week 04 — PDF and Knowledge-Base Q&A Bot

## Project overview
A beginner-friendly, local Retrieval-Augmented Generation (RAG) learning project for a **fictional campus library and examination FAQ**. It ingests four TXT documents and one two-page text PDF, splits content into chunks, creates local TF-IDF vector representations, retrieves evidence, and explicitly abstains when evidence is insufficient.

**Execution mode:** local/offline after dependencies are installed. No paid API, cloud LLM, credentials, or external dataset is used. The response stage is extractive/template-based rather than an LLM generation call; this keeps every answer traceable to retrieved evidence.

## Folder structure
```text
week-04-pdf-knowledge-base-qa-bot/
├── data/
│   ├── documents/                 # Four fictional TXT source documents
│   ├── pdf/                       # Two-page fictional handbook PDF
│   └── boundary_100_words.txt
├── outputs/                       # Generated extraction, chunking and vector-store files
├── tests/
│   └── test_bot.py
├── manifest.csv
├── questions.csv                  # Eight labeled questions, including two unsupported
├── rag_bot.py
├── requirements.txt
├── evaluation.csv
└── README.md
```

## Setup (Python 3.10+)
Open a terminal in this folder.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Exact execution commands
1. Extract the first two pages of the approved sample PDF:
```bash
python rag_bot.py --extract-pdf
```
Compare `outputs/pdf_extraction.txt` with the two pages in `data/pdf/fictional_student_handbook.pdf`. The supplied PDF is text-based; visual layout elements such as font styling and spacing are not preserved by text extraction. No missing body text was observed in the generated sample during the project run.

2. Run the 100-word chunking exercise (40-word windows, 10-word overlap):
```bash
python rag_bot.py --chunk-demo
```
The expected zero-based word start offsets are 0, 30 and 60 (the final window already reaches the 100th word). Inspect `outputs/chunking_demo.txt`, especially the sentence near the first chunk boundary. A 10-word overlap carries boundary-adjacent words into the next chunk. For a sentence longer than the overlap, increase overlap (for example, to 15) or reduce chunk size and compare retrieval. The demo records the required 40/10 configuration.

3. Ingest documents and build the vector store:
```bash
python rag_bot.py --ingest
```
This reads all four TXT files and both PDF pages, chunks each source, creates TF-IDF sparse-vector embeddings, and saves vectors with source ID, filename, page, publication date and word offsets in `outputs/vector_store.json`.

4. Start the interactive Q&A loop:
```bash
python rag_bot.py
```
Ask questions repeatedly. Type `exit` or `quit` to stop. Empty input is handled without crashing.

5. Ask one question from the command line:
```bash
python rag_bot.py --ask "How long can undergraduate students borrow books?"
```

6. Run tests:
```bash
python -m unittest discover -s tests -v
```

## RAG architecture and workflow

### Ingestion path
```text
TXT files + approved PDF
          |
          v
Document loading / PDF text extraction
          |
          v
Manifest metadata + source/page identifiers
          |
          v
Word chunking (80 words, 15-word overlap)
          |
          v
TF-IDF vector embedding
          |
          v
Local vector store (vectors + chunk text + metadata)
```

### Query path
```text
User question
      |
      v
Question vectorization (same fitted vocabulary and IDF)
      |
      v
Cosine-similarity retrieval (top 3 chunks)
      |
      v
Evidence threshold check
      |
      +---- no chunk passes ----> Explicit NO_EVIDENCE abstention
      |
      +---- evidence found ----> Source-labeled extractive answer
```

**Data stored between the paths:** chunk text, sparse-vector values, vocabulary/IDF model data, source ID, filename, page number, publication date, and chunk word offsets. No conversation history is persisted.

## Eight labeled questions
See `questions.csv`. Q01–Q06 are supported by the sample corpus. Q07 (hostel fee) and Q08 (football result) are deliberately unsupported. The expected source IDs are labeled before evaluation.

## General answer vs grounded answer (leave policy)
- **General answer (not grounded):** “Leave is usually requested in advance and approved by the appropriate authority.” This is generic guidance and may not match a particular institution.
- **Grounded answer:** “According to HAN-003, planned leave should be requested at least two working days in advance. Emergency or medical leave should be reported as soon as possible. Approval is not automatic; the class advisor reviews the reason.”
- **Why RAG helps:** the second answer is tied to a retrieved fictional handbook excerpt and names its source. This project displays retrieved text rather than asking an LLM to paraphrase it.

## Embeddings and vector storage
This project uses scikit-learn's local `TfidfVectorizer` to convert each chunk into a sparse numerical vector and cosine similarity to rank results. The vector store is a JSON file for easy inspection. This is a lightweight lexical vector baseline, not a neural semantic embedding model such as Sentence Transformers. Synonyms and paraphrases may therefore retrieve less reliably.

## Evaluation and observations
`evaluation.csv` records the expected behavior and actual observed result from the local run. Scores are based on the configured TF-IDF retrieval and threshold (0.12); a low score triggers abstention. Re-run the evaluation after changing chunk size, overlap, or threshold.

## Dependencies
- Python 3.10+
- pypdf — PDF text extraction
- scikit-learn and NumPy — TF-IDF vectors and cosine similarity
- reportlab — included for reproducibility if regenerating the fictional sample PDF (the provided PDF is already included)

## Known limitations
1. TF-IDF is lexical and does not understand meaning as well as transformer-based sentence embeddings.
2. The answer stage is extractive/template-based; it is not an LLM and does not generate a fluent multi-step explanation.
3. The sample data is fictional and must not be used as real college policy.
4. PDF extraction may not preserve tables, images, columns, or visual formatting in scanned documents.

## Reproducibility and safety
All sample inputs are fictional and included in `data/`. No credentials or private data are needed. Do not commit `.env`, `.venv/`, model caches, or real student records. The vector store and evidence outputs can be regenerated using the commands above.


## Recorded run observation
- Evaluation: 8/8 labeled questions matched expected behavior at threshold 0.12.
- Unit tests: 3 tests passed (chunk offsets, invalid chunk configuration, and empty text).
- Boundary check: 40/10 windows start at word offsets 0, 30 and 60; the sentence begins near the end of Chunk 1 and appears completely in Chunk 2 because the 10-word overlap carries the boundary words forward.
