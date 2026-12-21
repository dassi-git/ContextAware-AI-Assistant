# ContextAware AI Assistant – Hybrid RAG over Project Notes

![Python](https://img.shields.io/badge/Python-3.13-3776AB)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-Workflows-8A2BE2)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini-412991)

An AI assistant that answers questions about a software project from its working notes – the kind of files AI coding tools leave behind (`.claude/`, `.cursor/`, `.kiro/`).
It combines **semantic search** for open questions with **structured extraction** for "list everything" questions, and routes each question to the right path.

<p align="center">
  <img src="docs/demo.gif" alt="Asking an open question (semantic search) and then for all decisions (structured list)" width="900">
</p>
<p align="center"><sub>Demo with Hebrew and English subtitles · <a href="docs/demo.webm">sharper video (webm)</a></sub></p>

## How it works

```mermaid
flowchart LR
    subgraph Ingestion["ingest.py (run once)"]
        docs[Project notes<br/>.md / .txt] --> idx[(Vector index<br/>storage/)]
        docs --> ext[LLM extraction<br/>Pydantic schema] --> json[(extracted_data.json<br/>decisions · rules · warnings)]
    end
    subgraph Workflow["app.py – event-driven workflow"]
        q([Question]) --> router{router}
        router -- list / summary question --> json
        router -- open question --> idx
        json --> gen[generate]
        idx -- top 5 chunks --> gen
        gen --> a([Answer])
    end
```

1. **Ingestion** – `ingest.py` reads the notes, builds a vector index with OpenAI embeddings, and uses `structured_predict` with a Pydantic schema to extract every **decision, rule and warning** into a typed JSON file, each tagged with the file it came from.
2. **Routing** – the workflow's `router` step checks the question for list-style keywords ("list", "decisions", "rules", "summarize" – in Hebrew). List questions are answered from the extracted JSON; everything else goes to semantic retrieval (top 5 chunks).
3. **Generation** – the `generate` step builds a prompt for the chosen path. For semantic answers the model is told to say so when the information is not in the context, instead of guessing.

The workflow is built from LlamaIndex `Workflow` steps connected by typed events, and `draw_all_possible_flows` renders it to [workflow_graph.html](workflow_graph.html).

## Why two paths

Semantic search retrieves the few most similar chunks, so it is good at "how does X work?" but unreliable for "list **all** the decisions" – some will be in chunks that were not retrieved. Extracting the structured items once, at ingestion time, makes those questions complete and cheap to answer.

## Getting started

Requirements: Python 3.13 and an OpenAI API key.

```bash
pip install -r requirements.txt
cp .env.example .env          # add your OPENAI_API_KEY

python ingest.py              # build the index and extract structured data
python app.py                 # open http://127.0.0.1:7860
```

A ready-made index and extraction of the sample notes are included, so `python app.py` also works without running ingestion first.

> On a network that inspects TLS traffic, point `SSL_CERT_FILE` at the network's CA certificate. As a last resort for local development, `ALLOW_INSECURE_SSL=1` in `.env` turns certificate checks off.

## Example questions

The sample notes are in Hebrew, so questions are too:

| Question | Path |
|---|---|
| תן לי רשימה של כל ההחלטות והחוקים בפרויקט | Structured (JSON) |
| מה המגבלה של ספריית הגרפים ואיך מתמודדים איתה? | Semantic |
| מהן דרישות הזיכרון עבור Docker? | Semantic |

## Tech stack

Python, LlamaIndex (Workflows, VectorStoreIndex, structured outputs), OpenAI (`gpt-4o-mini`, `text-embedding-3-small`), Pydantic, Gradio.

## Project structure

```
ingest.py                  Ingestion: vector index + structured extraction
app.py                     Event-driven RAG workflow and Gradio chat UI
my_web_api/data_source/    Sample project notes (.claude, .cursor, .kiro)
storage/                   Persisted vector index
extracted_data.json        Extracted decisions, rules and warnings
workflow_graph.html        Generated workflow diagram
```

## Limitations and next steps

- The router uses keywords. An LLM-based classifier would handle questions phrased in other ways.
- The structured path sends the whole JSON to the model; for a large project it should filter by type or file first.
- Answers do not cite their sources yet, although each extracted item and retrieved chunk already carries its file name.
