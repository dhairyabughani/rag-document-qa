---
title: RAG Document QA
emoji: 📄
sdk: streamlit
app_file: streamlit_app.py
---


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
2. Write questions in `data/eval_qa.json` (`answer_contains` = a phrase that appears in the correct passage)
3. Run:
```bash
python evaluate.py --docs data/docs --qa data/eval_qa.json --k 5
```

### Benchmark
A small, self-built benchmark: **4 PDFs** (20 ML/NLP concepts + 3 topic notes on deep learning, search/IR and MLOps, written for this project) and **55 questions**, most of them paraphrased so they share few words with the source passage. A question counts as a hit when one of the top-5 retrieved chunks contains the gold phrase. This is a limited, synthetic benchmark, so treat the numbers as a comparison between retrieval strategies, not as a claim about real-world performance.

### Results (top-5, overlap 120)

**Chunk size 800**

| Chunking  | Retrieval       | Hit@5 | MRR   |
|-----------|-----------------|-------|-------|
| fixed     | bm25            | 0.964 | 0.882 |
| fixed     | dense           | 0.964 | 0.815 |
| fixed     | hybrid (RRF)    | 1.000 | 0.902 |
| fixed     | hybrid + rerank | 1.000 | 0.958 |
| recursive | bm25            | 0.964 | 0.882 |
| recursive | dense           | 0.982 | 0.840 |
| recursive | hybrid (RRF)    | 1.000 | 0.937 |
| recursive | hybrid + rerank | 1.000 | **0.982** |

**Chunk size 400**

| Chunking  | Retrieval       | Hit@5 | MRR   |
|-----------|-----------------|-------|-------|
| fixed     | bm25            | 0.945 | 0.913 |
| fixed     | dense           | 0.964 | 0.785 |
| fixed     | hybrid (RRF)    | 1.000 | 0.932 |
| fixed     | hybrid + rerank | 1.000 | 0.970 |
| recursive | bm25            | 0.945 | 0.867 |
| recursive | dense           | 1.000 | 0.843 |
| recursive | hybrid (RRF)    | 1.000 | 0.927 |
| recursive | hybrid + rerank | 1.000 | 0.970 |

**Takeaways**
- Fusing BM25 and dense retrieval with RRF raises MRR over either one alone (recursive, size 800: 0.882 BM25 / 0.840 dense → 0.937; size 400: 0.867 / 0.843 → 0.927).
- Cross-encoder re-ranking adds a further gain, MRR 0.937 → 0.982 (size 800) and 0.927 → 0.970 (size 400), and reaches Hit@5 of 1.000 in every configuration.
- Chunking matters less than the retrieval method: recursive beat fixed-window chunking at size 800 (0.982 vs 0.958 MRR after re-ranking), but the two tied at size 400 (0.970).
- Dense retrieval alone has the lowest MRR in every configuration (0.785-0.843): it often finds the right passage but ranks it lower.
- With only 55 questions, one question equals about 1.8 percentage points of Hit@5, so small Hit@5 differences (e.g. 0.964 vs 0.982) are within noise. MRR is the more informative metric here.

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
