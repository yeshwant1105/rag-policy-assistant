
RAG Policy Assistant

Overview

This project implements a Retrieval-Augmented Generation (RAG) system for answering company policy questions using semantic retrieval and grounded LLM responses.

The focus areas are:

Prompt engineering

Hallucination control

Retrieval grounding

Evaluation methodology

Architecture

User Query
→ Gemini Embedding (gemini-embedding-001)
→ FAISS Vector Search
→ Top-K Retrieval
→ Prompt Construction
→ Gemini 2.5 Flash Response

Data Preparation

Documents are chunked using:

Chunk size: 700 characters

Overlap: 120 characters

Rationale

700 characters preserve policy coherence while maintaining retrieval precision.
Overlap prevents important clauses from being split between chunks.

Prompt Engineering

Prompt V1 (Initial)

A simple instruction-based prompt without strict grounding.

Observed issues:

No structured output

No citation requirement

Higher hallucination risk

Prompt V2 (Improved)

Enhancements:

Strict grounding rules

Explicit refusal instruction

Structured response format

Supporting evidence requirement

Partial-answer handling

Result:

Reduced hallucinations

More deterministic responses

Improved traceability

Evaluation

Tested with:

Fully answerable questions

Partially answerable questions

Unanswerable questions

Question — Result
Refund window — ✅ Correct
Shipping refundable — ✅ Correct
Cancel after shipping — ✅ Correct
Student discount — ✅ Refused
Crypto payment — ✅ Refused

The system avoided hallucination in all unanswerable cases.

Edge Case Handling

A similarity threshold is applied during retrieval.
If no relevant chunk is found, the system returns:

"No relevant policy information found in the knowledge base."

Trade-offs

Larger chunks improve context but reduce precision.

Strict prompts reduce hallucination but increase conservative refusals.

Threshold tuning affects retrieval recall vs precision.

Future Improvements

Hybrid search (BM25 + vector)

Cross-encoder reranking

Automatic evaluation metrics

Confidence scoring

JSON schema validation

Setup Instructions

python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py

Author

Yeshwant Chintakindi
B.Tech (Electronics & Communication Engineering)
AI & LLM Systems Enthusiast
GitHub: https://github.com/yeshwant1105