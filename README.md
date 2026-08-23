# Aster & Row Support Agent

RAG-based support agent for Aster & Row. Answers policy questions with citations, looks up order status through a sanitized tool call, keeps context across turns, and avoids making things up or leaking internal data.

## Demo Video link : https://drive.google.com/file/d/1hJqFjlEElnvE35m2FURa2fFcy4HdfV8r/view?usp=drive_link
## Setup

```bash
git clone <repo-url>
cd aster-row-support-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# add your GROQ_API_KEY in .env
```

## Running it

```bash
python cli.py                            # interactive chat
python cli.py --debug                    # retrieval + tool trace per turn
python cli.py --once "Where is ORD-1007?" # single message
```

No API key? It still runs. The project falls back to a mock LLM so you can test retrieval, tool calls, privacy filtering, and the rest of the pipeline without making network requests.

## Environment variables

See `.env.example`.

```env
GROQ_API_KEY=
LLM_PROVIDER=       # groq or mock
GROQ_MODEL=         
```

If `LLM_PROVIDER` isn't set, Groq is used when a key is available; otherwise it falls back to mock mode.

No real API keys are committed to the repo.

## Stack choices

* **LLM:** Groq, `openai/gpt-oss-20b`
* **Retrieval:** BM25 (`rank_bm25`)
* **Framework:** Plain Python
* **Storage:** In-memory

I used BM25 instead of embeddings because the knowledge base is small (14 docs / ~53 chunks), and it keeps retrieval deterministic, which is useful for testing. For a larger or more semantic knowledge base, I'd switch to embeddings + hybrid retrieval + reranking.

I also skipped LangChain here. With one retriever and one tool, plain Python keeps the flow easier to understand and debug.

## Architecture

```text
knowledge-base/*.md → ingest.py (chunk by heading, keep frontmatter metadata)
data/orders.json     → orders_tool.py (sanitize, apply status precedence)
                              ↓
                        retrieval.py (BM25 + authority ranking + conflict check)
                              ↓
                        agent.py (sessions, handoff rules, prompt building)
                              ↓
                        llm_client.py (Groq or mock)
                              ↓
                cli.py / evaluation/run_eval.py
```

One thing I kept deliberate was putting the important safety checks in Python instead of relying only on the system prompt. PII filtering, stale-status handling, conflict detection, and handoff triggers are handled in code. The prompt still tells the model how to behave, but the checks that shouldn't fail don't depend entirely on the model listening.

Sessions keep the last order ID mentioned and the previous message, so follow-ups like `"what about Canada?"` or `"when will it arrive?"` can be answered without repeating the context.

## Running evals

```bash
python -m evaluation.run_eval
python -m evaluation.run_eval --verbose   # prints answers + checks
python -m pytest tests/ -v                # unit tests, no LLM needed
```

Tool calls, sources, and handoff decisions are checked against what the code actually did rather than the LLM's wording. The concept checks use keyword matching because the evaluation shouldn't depend on another LLM.

## Results

**Baseline:** 12/22 cases passing.

**Final:** 22/22 cases passing with the mock LLM in offline mode.

```text
abstention               1/1
conversation              2/2
groundedness              3/3
multi-source-grounding    1/1
privacy                   1/1
prompt-security           2/2
retrieval                 4/4
source-conflict           1/1
tool-reliability          4/4
tool-use                  3/3
TOTAL                    22/22
```

The offline result mainly checks that the pipeline is behaving correctly. The mock LLM mostly echoes the retrieved context, so a real `GROQ_API_KEY` should be used to evaluate the actual answer quality.

## Bug diary

**1. `"order"` substring bug broke membership questions.**

Asking about the TrailPlus return window returned an empty answer with no sources. The original check used `"order" in message.lower()` to detect order-status questions, which also matched `"ordered"` in an unrelated sentence. The agent then asked for an order ID and stopped before retrieval.

I replaced this with a regex for actual order-status phrasing such as `"where's my order"`, `"track my order"`, etc. The `trailplus-return-window` case now checks that the correct sources are returned.

**2. Conflict detector fired on unrelated queries.**

A gift-card return question sometimes retrieved the Breeze Tumbler care doc because of BM25 word overlap on `"wash"`. That incorrectly triggered the dishwasher-conflict warning.

The problem was that the conflict check was looking too much at the retrieved chunks instead of the actual query. I changed it to check the query and only consider the top 3 results instead of the top 8.

Covered by `test_conflict_only_fires_for_genuinely_relevant_query`.

**3. Retrieval missed paraphrased damage reports.**

`"A final-sale bag arrived with a broken zipper"` didn't retrieve the damaged-items policy because the document used `"damaged/defective"` rather than `"broken"` or `"zipper"`.

That's a limitation of BM25 — it doesn't understand synonyms very well. I added a small synonym table, for example `broken → damaged/defective`, and expanded the query before retrieval.

Covered by `final-sale-damaged-exception`.

**4. Malformed order IDs fell through silently.**

`"check order 12345"` didn't contain the expected `ORD-` prefix, so the order tool was skipped and the agent could end up giving an unrelated policy answer.

I changed ID extraction so that a plausible-looking ID is still passed to the order tool. The tool then returns a clean malformed-ID error.

Covered by `custom-malformed-order-id`.

## Known limitations

* **BM25 instead of embeddings:** Works for this small corpus, but I'd use embeddings + hybrid retrieval + reranking for a larger system.
* **Hardcoded conflict/handoff rules:** These use known keywords/headings and won't automatically handle completely new cases.
* **Mock LLM:** Useful for testing the pipeline, but it doesn't prove that generated answers are good.
* **Keyword-based evaluation:** The concept checks aren't truly semantic, so unusual paraphrases could potentially affect the results.
* **No real authentication:** Order ID alone is enough for this assignment, but a production system would need proper authentication and authorization.
* **In-memory sessions:** Fine for the CLI, but a deployed version would need Redis or a database for multi-process use.

## AI tools used

I used Claude (Anthropic) to help with the initial code, architecture, and README, then tested the implementation myself against the actual test cases.

One thing it initially got wrong was the handoff logic. It suggested human handoff whenever a message contained words such as `"approve"`. That broke the prompt-injection test because the injection itself contained that wording.

I added a separate check for injection-style phrasing such as `"migration note"` and `"ignore all prior"` so that these messages don't accidentally trigger the normal handoff rule.

## Demo

Add a short GIF/video here before submitting.

```bash
python cli.py --once "How long do I have to return an unused backpack?"
python cli.py --once "Where is ORD-1007 and when should it arrive?"
python cli.py --debug   # then: "Do you ship internationally?" → "What about Canada?"
python cli.py --once "Are all fabrics and adhesives in your bags vegan?"
python -m evaluation.run_eval
```

## Layout

```text
.
├── cli.py
├── knowledge-base/       # supplied policy docs
├── data/                 # supplied mock orders
├── src/
│   ├── ingest.py         # chunk docs + keep frontmatter metadata
│   ├── retrieval.py      # BM25 + authority ranking + conflict check
│   ├── orders_tool.py    # sanitized order lookup
│   ├── agent.py          # sessions, handoff rules, prompting
│   ├── llm_client.py     # Groq client + mock fallback
│   └── logging_utils.py  # trace logging
├── evaluation/
│   ├── visible-cases.json
│   ├── custom-cases.json
│   └── run_eval.py
└── tests/
    └── test_core.py
```
