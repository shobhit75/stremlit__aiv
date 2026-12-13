# actual_ai: customer message routing agent

A supervised TensorFlow intent classifier (77 banking intents) with per-user memory,
optional Claude-written replies, human feedback retraining and an evaluation suite.

Flow: redact personal data -> classify -> recall memory -> decide
(`auto_route`, `urgent_escalation`, `human_review`) -> reply -> log for feedback.

## Results (held-out Banking77 test set, 3,080 messages)

| Measure | Value |
|---|---|
| Accuracy | 92.2% |
| Macro F1 | 92.2% |
| Top-3 accuracy | 98.2% |
| Logistic regression baseline (same features) | 90.8% |
| Handled without human review | 92.4% of messages, 95.6% correct |
| Off-topic messages sent to a human (CLINC150) | 85.9% |

Full report: `reports/evaluation.xlsx` and the charts beside it.
The test messages resemble the training data, so expect lower accuracy on your own traffic.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m agent.train          # downloads and verifies data, trains, promotes
python -m agent.evaluate       # Excel report and charts
AGENT_API_KEY=change-me uvicorn agent.api:create_app --factory
```

Interactive API docs are at http://localhost:8000/docs.

```bash
curl localhost:8000/v1/messages -H "X-API-Key: change-me" \
  -H "Content-Type: application/json" \
  -d '{"user_id":"u1","message":"my card was stolen"}'
```

Environment variables are listed in `.env.example` (export them; the file is not loaded automatically).

* `ANTHROPIC_API_KEY` enables replies and `python -m agent.evaluate --judge 30`.
  Without it the agent routes only and returns `reply: null`.
* `MEM0_API_KEY` switches memory to Mem0 Platform. Without it, recent messages are kept in SQLite.

## Feedback loop

`POST /v1/feedback` with a `prediction_id` and the `correct_intent`, then run
`python -m agent.train` and restart the server. The new model is promoted only if
validation accuracy is at least 85% and no more than 0.5 points below the current one.
Review corrections before retraining, since they become training labels.

## Before real production use

* Claude and Mem0 calls are tested with stand-ins only. Try them with real keys.
* The Dockerfile has not been built yet.
* One shared API key: call this from your backend, never a browser, and set `user_id` there.
* Redaction is pattern-based and misses names and addresses.
* Messages are stored unencrypted in SQLite (one instance only) with no expiry.
  `DELETE /v1/users/{id}` removes a user's data from SQLite or Mem0 memory and the prediction log,
  but not from models already trained on their corrections.
* No rate limiting, drift monitoring or automatic rollback.
* Retrain on your own labelled messages; these intents are from a public dataset.

## Data

Banking77 by PolyAI (CC BY 4.0). CLINC150 by Larson et al. (CC BY 3.0).

## Put the Mem0 key in Vercel with Terraform (1.11+)

```bash
cd terraform
read -rsp "Vercel token: " VERCEL_API_TOKEN; export VERCEL_API_TOKEN; echo
read -rsp "Mem0 key: " TF_VAR_mem0_api_key; export TF_VAR_mem0_api_key; echo
terraform init && terraform apply
unset VERCEL_API_TOKEN TF_VAR_mem0_api_key
```

This creates an `actual-ai` Vercel project and stores the key. It does not deploy the agent.
The app does not run on Vercel Functions as written: TensorFlow is too large for the standard
size limit, trained model files are not in Git, and SQLite storage would not persist.

## Production surface

The API exposes `/health` for liveness and `/ready` for readiness. Readiness verifies that a
promoted model is loaded and that the prediction store is writable, making it suitable for
container orchestrators. Every response includes `X-Request-ID` and `X-Response-Time-Ms`;
callers may provide their own request ID for tracing. Browser access is disabled by default and
can be explicitly enabled with `AGENT_CORS_ORIGINS`.

The message endpoint has a bounded per-process rate limit controlled by
`AGENT_RATE_LIMIT_PER_MINUTE`. This is a safety net, not a replacement for a shared gateway
limit when running multiple replicas. SQLite uses WAL mode and indexed user lookups. Keep
`/app/var` on persistent storage, and run
`python -c 'from agent import store; print(store.purge_older_than())'` on an operator-controlled
schedule to remove old, uncorrected prediction logs.

## Run with Docker Compose

```bash
cp .env.example .env
# Set any optional API keys in .env before starting.
docker compose up --build
curl http://localhost:8501/_stcore/health
```

The image trains and promotes a model during the build, then runs as an unprivileged user with
a read-only root filesystem. For a multi-instance deployment, put a shared API gateway in front
of the service, use managed Mem0 rather than local SQLite memory, and mount persistent storage
for `/app/var`.

## Streamlit app

This repository includes a browser-based UI in `streamlit_app.py`. It uses the same trained
classifier, privacy redaction, memory backend, Claude reply integration, human-review action,
and feedback loop as the HTTP API.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m agent.train
streamlit run streamlit_app.py
```

Open http://localhost:8501. Set `ANTHROPIC_API_KEY` to enable generated replies; without it,
the app still classifies and routes messages. Use a stable non-sensitive User ID in the sidebar.
The feedback panel saves corrections to SQLite for the next training run. Never enter passwords,
PINs, CVVs, OTPs, or full card numbers.

For Docker Compose, copy `.env.example` to `.env`, set the required values, and run
`docker compose up --build`. The Streamlit container listens on port 8501 and persists its local
runtime data in the `agent-data` volume.
