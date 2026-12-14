# LangGraph Ops Triage Agent

**Live demo:** https://ca-langgraph-ops-agent.wonderfultree-debc972e.uksouth.azurecontainerapps.io/ (Azure Container Apps, scale to zero - the first load after idle can take a few seconds)

[![ci](https://github.com/damonshetty/langgraph-ops-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/damonshetty/langgraph-ops-agent/actions/workflows/ci.yml)

A small, **zero-spend** portfolio demo (all tickets and policies are synthetic): an operations/support ticket triage agent built with
**Python + FastAPI + LangGraph**, with a human-approval checkpoint, a grounding/injection critic, a pytest
suite and a CI-blocking eval gate. It runs offline with a deterministic provider - no API keys, no cloud, £0.

## What it does

~~~
START -> intake --injection--> refuse_unsafe -> END
            |
         classify -> retrieve --no evidence--> refuse_unverified -> END
                        |
        +------------> draft -> critic --pass, read-only------> complete -> END
        |                         |   \--pass, mutating--> human_review  [INTERRUPT: waits for a person]
   retry_draft <--fail, retries left     |                      approve -> execute_action -> complete
                          \--fail, out of retries--> escalate    reject  -> complete (nothing executed)
~~~

* **Classify** a ticket (password reset, refund, outage, delivery, data deletion, general, unknown).
* **Retrieve** approved policy/runbook snippets (`app/knowledge.py`); no evidence = **refuse, don't guess**.
* **Draft** a structured reply (every factual sentence carries citations) plus an allow-listed tool action.
* **Critic** checks citations exist, numbers/wording are supported by the cited snippets, the action is allowed and
  inside policy (refund cap £50). Failed drafts loop back once in strict mode, then escalate.
* **Human-in-the-loop**: any mutating action pauses the graph with `interrupt()`; a reviewer approves or
  rejects via the API/UI and the *same thread resumes*. Nothing runs before approval.
* **Prompt-injection defence in depth**: input normalisation (NFKC, zero-width stripping) + pattern scan, ticket text
  treated as untrusted data, action allow-list, refund cap, mandatory approval, output critic.

## Run it

~~~bash
cd langgraph-ops-agent        # the cloned repository folder
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python -m pytest                    # 88 tests
python evals/run_evals.py           # eval gate: exit 1 on regression (35 cases)
uvicorn app.main:app_factory --factory --reload      # http://127.0.0.1:8000  (dashboard)  /docs (OpenAPI)
~~~

Docker:

~~~bash
docker compose up --build           # http://127.0.0.1:8000, SQLite checkpoints in a named volume
~~~

Try it from the shell:

~~~bash
curl -s -X POST localhost:8000/tickets -H 'content-type: application/json' \
  -d '{"subject":"Refund","body":"Please refund £30 for ORD-1001"}'          # -> status: awaiting_approval
curl -s localhost:8000/pending
curl -s -X POST localhost:8000/tickets/<thread_id>/review -H 'content-type: application/json' \
  -d '{"decision":"approve","reviewer":"damon"}'                              # -> completed_executed
~~~

## Hosted demo
The live demo runs the same Docker image on Azure Container Apps with `PROVIDER=local`, so it makes no model calls and holds no API keys. It scales to zero when idle; the SQLite checkpoints live inside the container, so **tickets and paused approvals reset when the app scales to zero or is redeployed**. Configuration placeholders are in `.env.example`.

## API

| Method & path | Purpose |
|---|---|
| `POST /tickets` | Run the graph for a new ticket (new thread). Returns state + step trace; may be `awaiting_approval` |
| `GET /tickets`, `GET /tickets/{id}` | List / inspect a ticket (state, evidence, critic result, trace) |
| `POST /tickets/{id}/review` | `{decision: approve|reject}` - resumes the paused thread (409 if not paused) |
| `GET /tickets/{id}/history` | Checkpoint history (basis for LangGraph time travel) |
| `GET /pending`, `GET /actions`, `GET /stats` | Approval queue, executed (simulated) actions, telemetry |
| `GET /graph`, `GET /evals/latest` | Mermaid source of the graph; last eval gate result |

## Provider interface (local by default, hosted ready)

`app/providers.py` defines `LLMProvider` (`classify`, `draft`). `LocalProvider` (default) is deterministic and
deliberately imitates one real LLM failure (an uncited ETA on the first outage draft) so you can watch the critic and
retry edge work. `ChatCompletionsProvider` talks to OpenAI or Azure OpenAI over plain `httpx`; select with
`PROVIDER=openai` or `PROVIDER=azure_openai` plus env vars (see `make_provider`). It is covered only by mocked-transport
unit tests - **never run against a live service here** (no keys, no spend). Output is validated by Pydantic; malformed
output fails closed (retry, then escalate).

## LangGraph concepts mapped to .NET / Semantic Kernel

| LangGraph | What it is here | Closest .NET / Semantic Kernel idea |
|---|---|---|
| `StateGraph(TicketState)` | The workflow definition: nodes + edges, then `.compile()` | SK **Process Framework** (`ProcessBuilder` -> `Build()`); or a Durable Functions orchestrator; Agent Framework **Workflows** |
| `State` (`TypedDict`, `app/state.py`) | One typed bag of data passed through the graph | A strongly-typed state record/class passed between process steps (plain C# `record` / `KernelProcessStepState<T>`) |
| Reducer (`Annotated[list, operator.add]`) | How a node's partial update merges (append vs overwrite) | Explicit merge logic in your step code; no built-in equivalent |
| **Node** (a function returning a partial state update) | `draft`, `critic`, `execute_action`... | An SK **process step** (`KernelProcessStep` with a `[KernelFunction]`), or a Durable Functions activity |
| **Edge** / **conditional edge** (`add_conditional_edges`) | `after_critic` returns the next node name | `.OnEvent(...).SendEventTo(...)` routing in SK Process; `if/else` between activities in Durable Functions |
| Cycle (`retry_draft -> draft`) | Bounded retry loop | A loop in an orchestrator, or a process step re-emitting an event (you add the bound) |
| **Checkpointer** (`MemorySaver`, `SqliteSaver`) + `thread_id` | State saved after every step, keyed by thread | Durable Functions **orchestration history / instance id**; SK Process state persistence (Dapr / Orleans runtimes) |
| `interrupt()` + `Command(resume=...)` | Pause for a human, resume the same thread later | Durable Functions **external events** (`WaitForExternalEvent`); SK Process "wait for event" step; Azure Logic Apps approval |
| `get_state_history` (time travel) | Replay/fork from any checkpoint | Durable Functions history inspection (no fork) |
| `END` | Terminal node | Process completion / orchestrator return |
| Provider protocol (`LLMProvider`) | Swap local / OpenAI / Azure | `IChatCompletionService` / `Microsoft.Extensions.AI` `IChatClient` |
| Pydantic models for LLM output | Validate structured output | `System.Text.Json` + record types / SK structured output (`ResponseFormat`) |
| FastAPI + `TestClient` | HTTP layer + in-process tests | ASP.NET Core minimal APIs + `WebApplicationFactory` |
| `pytest` + `evals/run_evals.py` | Unit tests + CI-blocking eval gate | xUnit + a console eval runner (e.g. `Microsoft.Extensions.AI.Evaluation`) in CI |

(The .NET column is a conceptual mapping from memory of the SK/Durable docs, not code in this repo - double-check API
names against current docs before quoting them in an interview.)

## Honest limits

* Injection regexes are layer 1 and **will** miss paraphrases (eval case S03 shows one slipping through and being contained
  structurally by the approval gate). Real deployments add a classifier model, allow-listed tools and monitoring.
* Retrieval is lexical over 8 snippets; replace with a vector/hybrid store for real data.
* Executed actions are **simulated** (audit log in memory); the run index/checkpoints persist in SQLite.
* No auth on the API: it is bound to localhost for a demo. Add authentication before exposing it.

See `LEARNING_NOTES.md` for a guided tour and quiz.
