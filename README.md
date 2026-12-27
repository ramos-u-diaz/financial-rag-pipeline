# Financial RAG Pipeline

Ask questions about SEC 10-K filings in plain English and get answers with page citations. It covers the 2025 annual reports of Apple, Allstate, and Progressive.

A LangGraph agent works out what you are asking, searches the right filing with hybrid search and reranking, compares companies side by side, and asks for clarification when a question is unclear.

**Result: 94% correct on a 63-question test set checked against the original PDFs, and 89% on the held-out questions** ([details](#results)).

## Example

Answers are real output, lightly trimmed.

> **You:** How much did Apple spend on R&D in 2025?
> **Agent:** Apple spent $34,550 million on Research and Development (R&D) in 2025. (Apple_10K_2025.pdf, Page 27)
>
> **You:** What about its total operating expenses?
> **Agent:** Apple's total operating expenses for the year 2025 were $62,151 million. (Apple_10K_2025.pdf, Page 27)
>
> **You:** Which company had the highest total revenue in 2025?
> **Agent:** Apple had the highest total revenue in 2025. Apple's total revenue was $416,161 million (Page 32), followed by Progressive with $87,671 million (Page 114), and Allstate with $67.69 billion (Page 38).

If you ask "What were total revenues in 2025?" without naming a company, it asks which one you mean, and you can just reply "Allstate".

## How it works

```mermaid
flowchart TD
    Q["Question"] --> C["Add context from the chat history"]
    C --> E["Identify company and metric, write a search query"]
    E -->|"company unclear"| K["Ask for clarification"]
    E -->|"one company"| S["Hybrid search: Pinecone + BM25"]
    E -->|"several companies"| F["Research each company in parallel"]
    S --> R["Rerank with a cross-encoder"]
    R --> G["Answer with page citations"]
    F --> M["Combine into one comparison"]
```

Each company in a comparison goes through the same single-company search and answer steps.

| Step | Approach |
|---|---|
| **Parsing** | LlamaParse, with tables kept whole and an AI-written note on what each table covers |
| **Search** | Vector search (Pinecone, MiniLM embeddings) and keyword search (BM25), merged with reciprocal rank fusion |
| **Reranking** | Cross-encoder, with slots reserved for both tables and text |
| **Agent** | LangGraph with GPT-4o-mini: query rewriting, structured output with validation retries, conversation memory, parallel fan-out |
| **App** | FastAPI and a Streamlit chat page, run with Docker Compose |
| **Monitoring** | LangSmith traces for every step, prompt, and token count |

## Results

Each question is asked three times, because answers can vary between runs. The questions are split like a machine learning dataset: "tune" questions guided the improvements, and "holdout" questions were not used to choose them.

| Question set | Questions | Correct |
|---|---|---|
| Original | 13 | 100% |
| Tune | 29 | 94% |
| **Holdout** | 21 | **89%** |
| **All** | **63** | **94%** |

The eval also records whether search found the right page, which separates search failures from reading failures. A second set of 13 scripted conversations tests follow-ups, clarifications, and comparisons.

What moved the score, measured on the first 55 questions:

| Change | All | Holdout |
|---|---|---|
| Starting point | 79% | 76% |
| LLM-written search queries | 90% | 86% |
| Table notes and a rule for choosing between similar figures | 93% | 86% |

## What I learned

**A better parser made the system worse at first.** I replaced basic PDF text extraction with LlamaParse because these filings are full of tables. The score on my original 13 questions fell from 9 to 3. The tables were parsed well, but search could no longer find them: there were nearly three times as many chunks competing, and tables that are mostly numbers match poorly with a plain-English question. Hybrid search, reserved slots for tables, and the agent brought it to 12.

**Let the model write the search query.** I first removed company names from questions with hard-coded rules. That helped, but it broke on wording I hadn't planned for, such as "R&D" when the table says "Research and development". Having the model write a short search phrase in the filing's own language was the largest single gain.

**Similar numbers are harder than missing ones.** Allstate reports a combined ratio of 85.2 for all its property-liability business and 84.9 for one segment. Finding the right table was not enough. The model also needed a note saying what each table covers and a rule for which one to prefer.

**A holdout set keeps you honest.** The table notes raised the overall score but not the holdout score, so they mostly fixed cases I was already looking at.

## Known limits

- **Very long tables can be missed.** The embedding model reads only the first 256 tokens, so a figure deep in a long balance sheet, such as Allstate's total assets, may not be found.
- **Allstate's combined ratio** is often given for one segment instead of the whole business.
- **Chat history is kept in memory**, so restarting the API clears it.
- **Three filings from one year.** Older figures are available only where the 2025 filings report them.

## Run it

You need Docker and API keys for OpenAI and Pinecone.

```bash
git clone https://github.com/ramos-u-diaz/financial-rag-pipeline.git
cd financial-rag-pipeline
cp .env.example .env      # then add your keys
```

LangSmith is optional. Set `LANGSMITH_TRACING=false` in `.env` if you don't use it.

**First time only:** load the processed filings into your Pinecone index. This needs Python 3.12 and **replaces everything in the index named in `.env`**.

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/embeddings/embed.py
```

**Start the app**, then open http://localhost:8501:

```bash
docker compose up --build
```

**Other commands:**

```bash
python chat.py                              # chat in the terminal
python eval/evaluate.py --repeats 3         # score the test set
python eval/evaluate_conversations.py       # test conversations
```

## Project structure

```
src/
  agents/graph.py          LangGraph agent
  retrieval/               hybrid search, reranking, and prompts
  ingestion/               PDF parsing, chunking, and table notes
  embeddings/embed.py      loads chunks into Pinecone
  api/main.py              FastAPI app
streamlit_app.py           chat page
eval/                      test questions, conversations, and saved results
data/                      filings and processed chunks
```

## Earlier versions and next steps

The first version was a simple search-and-answer pipeline, deployed to AWS and also tested with Claude Haiku on Amazon Bedrock. The current agent runs locally with Docker.

Next: make long tables searchable, store chat history in a database, and redeploy to AWS.
