# 📄 RAG Document Q&A: Hybrid Retrieval with Citations

Upload PDFs / text files and ask questions. Answers are generated **only from your documents** and come with numbered source citations (file + page).

Built from scratch (no LangChain) so every component is visible and measurable:

```
            ┌────────────┐   ┌───────────────────────────┐   ┌──────────────┐   ┌─────────┐
 PDF/TXT -> │  Chunking  │ ->│  BM25  +  Dense (FAISS)   │ ->│ RRF fusion + │ ->│   LLM   │-> answer + [1][2] citations
            │ (recursive)│   │  (sentence-transformers)  │   │ cross-encoder│   │         │
            └────────────┘   └───────────────────────────┘   └──────────────┘   └─────────┘
```

## Features
- **Chunking strategies**: recursive (paragraph → line → sentence aware, with overlap) vs. fixed-window baseline
- **Hybrid retrieval**: BM25 (lexical) + dense embeddings (semantic) merged with **Reciprocal Rank Fusion**
- **Cross-encoder re-ranking** (`ms-marco-MiniLM`) for precision on the final top-k
- **Citations**: every answer references `[n]` passages with file name and page
- **Pluggable LLM**: Ollama (local, free) or Anthropic API, or `none` for retrieval-only
- **FastAPI** backend + **Streamlit** UI + **Docker**
- **Evaluation script** comparing chunking × retrieval mode on Hit@k and MRR

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# LLM option A: local, free
#   install Ollama, then:  ollama pull llama3
# LLM option B: Anthropic
#   export ANTHROPIC_API_KEY=...   and   export LLM_PROVIDER=anthropic

streamlit run streamlit_app.py          # UI
# or
uvicorn app.api:app --reload            # API docs at http://localhost:8000/docs
```

### API example
```bash
curl -F "file=@paper.pdf" http://localhost:8000/upload
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is the main contribution?", "top_k": 5, "mode": "hybrid_rerank"}'
```

### Docker
```bash
docker build -t rag-qa .
docker run -p 8000:8000 -e LLM_PROVIDER=anthropic -e ANTHROPIC_API_KEY=... rag-qa
```

## Evaluation
1. Put your documents in `data/docs/`
2. Write 20–50 questions in `data/eval_qa.json` (`answer_contains` = a phrase that appears in the correct passage)
3. Run:
```bash
python evaluate.py --docs data/docs --qa data/eval_qa.json --k 5
```

### Results
> Fill this table with **your own** numbers after running `evaluate.py` on your corpus.

| Chunking  | Retrieval       | Hit@5 | MRR |
|-----------|-----------------|-------|-----|
| fixed     | bm25            |       |     |
| fixed     | dense           |       |     |
| recursive | bm25            |       |     |
| recursive | dense           |       |     |
| recursive | hybrid (RRF)    |       |     |
| recursive | hybrid + rerank |       |     |

For answer-level metrics (faithfulness, answer relevancy, context precision) you can plug the generated answers and retrieved contexts into [RAGAS](https://github.com/explodinggradients/ragas).

## Project structure
```
app/
  ingest.py      # loading + chunking strategies
  retriever.py   # BM25 + FAISS + RRF + cross-encoder
  generator.py   # Ollama / Anthropic prompting with citations
  pipeline.py    # ties everything together
  api.py         # FastAPI service
streamlit_app.py # UI
evaluate.py      # retrieval benchmark
tests/           # pytest unit tests
```

## Tests
```bash
pytest -q
```

## Limitations / future work
- In-memory index (re-built on each upload); swap in ChromaDB/Qdrant for persistence
- No OCR for scanned PDFs
- Add query rewriting and multi-turn memory
