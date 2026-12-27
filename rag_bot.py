from pathlib import Path
import argparse
import json
import re
from datetime import datetime, timezone

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DOC_DIR = ROOT / "data" / "documents"
PDF_DIR = ROOT / "data" / "pdf"
STORE_PATH = ROOT / "outputs" / "vector_store.json"
THRESHOLD = 0.12

def load_sources():
    """Load all approved TXT files and extract all pages from the approved text PDF."""
    records = []
    for path in sorted(DOC_DIR.glob("*.txt")):
        raw = path.read_text(encoding="utf-8")
        source_id = re.search(r"Source ID:\s*(\S+)", raw).group(1)
        records.append({"source_id": source_id, "filename": path.name, "page": 1,
                        "text": raw, "publication_date": re.search(r"Publication date:\s*(\S+)", raw).group(1)})
    for path in sorted(PDF_DIR.glob("*.pdf")):
        reader = PdfReader(str(path))
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            records.append({"source_id": "PDF-005", "filename": path.name, "page": page_no,
                            "text": text, "publication_date": "2026-12-05"})
    return records

def split_words(text, chunk_size=80, overlap=15):
    """Word-window chunking. start_offset is a zero-based word index."""
    words = text.split()
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        part = words[start:start + chunk_size]
        if not part:
            break
        chunks.append({"start_offset": start, "end_offset": start + len(part), "text": " ".join(part)})
        if start + chunk_size >= len(words):
            break
    return chunks

def ingest():
    """Chunk sources, create TF-IDF sparse-vector embeddings, and persist source/page metadata."""
    records = load_sources()
    chunks = []
    for record in records:
        for part in split_words(record["text"]):
            chunks.append({**record, **part})
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform([item["text"] for item in chunks])
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_method": "scikit-learn TF-IDF sparse vectors (local; no external API)",
        "threshold": THRESHOLD,
        "vocabulary": vectorizer.vocabulary_,
        "idf": vectorizer.idf_.tolist(),
        "chunks": chunks,
        "vectors": matrix.toarray().tolist()
    }
    STORE_PATH.parent.mkdir(exist_ok=True)
    STORE_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Ingested {len(records)} source records into {len(chunks)} chunks.")
    print(f"Saved local vector store: {STORE_PATH.relative_to(ROOT)}")

def retrieve(question, top_k=3):
    if not STORE_PATH.exists():
        raise FileNotFoundError("Vector store missing. Run: python rag_bot.py --ingest")
    data = json.loads(STORE_PATH.read_text(encoding="utf-8"))
    vectorizer = TfidfVectorizer(vocabulary=data["vocabulary"], ngram_range=(1, 2), stop_words="english")
    vectorizer.idf_ = np.array(data["idf"])
    query_vector = vectorizer.transform([question])
    vectors = np.asarray(data["vectors"], dtype=float)
    scores = cosine_similarity(query_vector, vectors)[0]
    order = np.argsort(scores)[::-1][:top_k]
    results = []
    for index in order:
        item = data["chunks"][int(index)]
        results.append({**item, "score": float(scores[index])})
    return results

def answer_question(question, top_k=3):
    results = retrieve(question, top_k)
    evidence = [item for item in results if item["score"] >= THRESHOLD]
    if not evidence:
        return {"status": "NO_EVIDENCE", "answer": "I cannot answer this from the approved knowledge base. Please consult the relevant college office.", "results": results}
    # Extractive grounded response: show evidence instead of inventing a generative answer.
    best = evidence[0]
    excerpt = best["text"].replace("\n", " ")
    return {"status": "GROUNDED_EVIDENCE_FOUND",
            "answer": f"Based only on {best['source_id']} (page {best['page']}), the relevant handbook/FAQ text is: {excerpt}",
            "results": results}

def print_result(question, result):
    print(f"\nQuestion: {question}")
    print(f"Status: {result['status']}")
    print(f"Answer: {result['answer']}")
    print("Retrieved evidence:")
    for item in result["results"]:
        print(f"- Source: {item['source_id']} | Page: {item['page']} | Score: {item['score']:.3f}")
        print(f"  Text: {item['text'][:500].replace(chr(10), ' ')}")
    if result["status"] == "NO_EVIDENCE":
        print("ABSTENTION: no retrieved chunk met the evidence threshold.")

def chat():
    if not STORE_PATH.exists():
        print("Knowledge base not indexed. Creating it now...")
        ingest()
    print("\nFictional Library & Examination FAQ Bot")
    print("Ask a question. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            print("Please enter a question (or type exit).")
            continue
        print_result(question, answer_question(question))

def extract_pdf_two_pages():
    paths = sorted(PDF_DIR.glob("*.pdf"))
    if not paths:
        print("No approved PDF found.")
        return
    reader = PdfReader(str(paths[0]))
    out = []
    for page_no, page in enumerate(reader.pages[:2], start=1):
        text = page.extract_text() or ""
        out.append(f"--- PAGE {page_no} ---\n{text}\n")
    output = ROOT / "outputs" / "pdf_extraction.txt"
    output.write_text("\n".join(out), encoding="utf-8")
    print(f"Extracted {min(2, len(reader.pages))} page(s) to {output.relative_to(ROOT)}")
    print(output.read_text(encoding="utf-8"))

def chunk_demo():
    text = (ROOT / "data" / "boundary_100_words.txt").read_text(encoding="utf-8")
    chunks = split_words(text, chunk_size=40, overlap=10)
    output = ["100-word demonstration | chunk size=40 | overlap=10"]
    for i, chunk in enumerate(chunks, 1):
        output.append(f"\nChunk {i}: start={chunk['start_offset']}, end={chunk['end_offset']}")
        output.append(chunk["text"])
    destination = ROOT / "outputs" / "chunking_demo.txt"
    destination.write_text("\n".join(output), encoding="utf-8")
    print("\n".join(output))
    print(f"\nSaved: {destination.relative_to(ROOT)}")

def main():
    parser = argparse.ArgumentParser(description="Local fictional-library RAG learning bot")
    parser.add_argument("--ingest", action="store_true", help="load, chunk, embed and store documents")
    parser.add_argument("--extract-pdf", action="store_true", help="extract first two PDF pages")
    parser.add_argument("--chunk-demo", action="store_true", help="run 100-word chunking demonstration")
    parser.add_argument("--ask", help="ask one question and exit")
    args = parser.parse_args()
    if args.ingest:
        ingest()
    elif args.extract_pdf:
        extract_pdf_two_pages()
    elif args.chunk_demo:
        chunk_demo()
    elif args.ask is not None:
        if not STORE_PATH.exists():
            ingest()
        print_result(args.ask, answer_question(args.ask))
    else:
        chat()

if __name__ == "__main__":
    main()
