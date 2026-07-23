# AI Negativity Detection Agent

A reusable REST API that measures the negative emotional temperature of a
conversation using contextual AI reasoning.

The service does **not** use an application-level list of negative keywords.
The configured language model evaluates the conversation's meaning, speaker
roles, progression, negation, quotation, sarcasm, frustration, hostility,
threats and escalation.

## Important distinction

GitHub hosts and distributes the source code. It does not automatically run
the model or provide a live public endpoint.

There are two ways others can use this project:

1. Clone the repository and run their own API.
2. Connect to a public URL that you deploy on a server with Ollama and the
   configured model.

## Features

- `POST /v1/analyze` REST endpoint
- Strict Pydantic input and output contracts
- Automatic OpenAPI documentation
- Context-aware AI assessment
- No application-level negative-word dictionary
- Configurable warning threshold
- Verified evidence excerpts
- Optional API-key authentication
- Configurable CORS
- Ollama host and model configuration
- Docker and Docker Compose
- Health and readiness endpoints
- Python, JavaScript and cURL examples
- Tests and GitHub Actions CI

## Architecture

```text
Client application
       |
       | HTTPS / JSON
       v
FastAPI REST API
       |
       v
NegativityDetectionAgent
       |
       | Ollama Chat API
       v
Configured language model
       |
       v
Structured AI result
       |
       v
Validation + fixed level mapping + evidence verification
       |
       v
JSON response
```

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | API liveness |
| `GET` | `/ready` | Ollama and model readiness |
| `GET` | `/v1/schemas/input` | Input JSON Schema |
| `GET` | `/v1/schemas/output` | Output JSON Schema |
| `POST` | `/v1/analyze` | Analyse a conversation |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/redoc` | ReDoc documentation |

## Input example

```json
{
  "request_id": "REQ-1001",
  "conversation_id": "CONV-CAKE-001",
  "messages": [
    {
      "speaker": "Customer",
      "message": "I ordered a cream cake, but you served a plain cake."
    },
    {
      "speaker": "Advisor",
      "message": "I am sorry. Please allow me to understand what happened."
    },
    {
      "speaker": "Customer",
      "message": "This is completely unacceptable and it has spoiled my mood."
    }
  ],
  "warning_threshold": 40,
  "max_context_messages": 8
}
```

## Output example

The precise score and wording are produced by the configured AI model and may
vary slightly.

```json
{
  "request_id": "REQ-1001",
  "conversation_id": "CONV-CAKE-001",
  "negative_temperature": 52,
  "level": "moderate",
  "is_negative": true,
  "emotional_state": [
    "frustration",
    "dissatisfaction"
  ],
  "evidence": [
    "This is completely unacceptable and it has spoiled my mood."
  ],
  "explanation": "The customer expresses clear dissatisfaction without severe threats or dangerous aggression.",
  "confidence": 0.94,
  "requires_warning": true,
  "warning_threshold": 40,
  "analysed_message_count": 3,
  "model_name": "qwen3.5:9b",
  "processing_time_ms": 2450
}
```

## Score levels

| Score | Level |
|---:|---|
| `0-19` | `calm` |
| `20-39` | `low` |
| `40-59` | `moderate` |
| `60-79` | `high` |
| `80-100` | `critical` |

## Run locally on Windows

Install Ollama and ensure it is running. Then pull the configured model:

```powershell
ollama pull qwen3.5:9b
```

Start the API:

```powershell
Copy-Item .env.example .env
.\run_local.ps1
```

Open:

```text
http://localhost:8000/docs
```

## Run locally on Linux or macOS

```bash
ollama pull qwen3.5:9b
cp .env.example .env
chmod +x run_local.sh
./run_local.sh
```

## Run with Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

The model-init container pulls the configured model before the API starts.
The first setup can take significant time because model files are large.

Open:

```text
http://localhost:8000/docs
```

## Connect with cURL

Without API-key authentication:

```bash
curl -X POST http://localhost:8000/v1/analyze   -H "Content-Type: application/json"   --data-binary @examples/request.json
```

With API-key authentication:

```bash
curl -X POST https://your-domain.example/v1/analyze   -H "Content-Type: application/json"   -H "X-API-Key: your-secret-key"   --data-binary @examples/request.json
```

## Connect from Python

```python
import httpx

response = httpx.post(
    "https://your-domain.example/v1/analyze",
    headers={"X-API-Key": "your-secret-key"},
    json={
        "conversation_id": "CONV-001",
        "messages": [
            {
                "speaker": "Customer",
                "message": "This service is completely unacceptable."
            }
        ],
        "warning_threshold": 40
    },
    timeout=180
)

response.raise_for_status()
result = response.json()

print(result["negative_temperature"])
print(result["level"])
print(result["requires_warning"])
```

## Connect from JavaScript

```javascript
const response = await fetch(
  "https://your-domain.example/v1/analyze",
  {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": "your-secret-key"
    },
    body: JSON.stringify({
      conversation_id: "CONV-001",
      messages: [
        {
          speaker: "Customer",
          message: "This service is completely unacceptable."
        }
      ],
      warning_threshold: 40
    })
  }
);

if (!response.ok) {
  throw new Error(await response.text());
}

const result = await response.json();
console.log(result);
```

## Configuration

Copy `.env.example` to `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `MODEL_NAME` | `qwen3.5:9b` | Model used for analysis |
| `KEEP_ALIVE` | `30m` | How long Ollama keeps the model loaded |
| `OLLAMA_TIMEOUT_SECONDS` | `180` | Model request timeout |
| `DEFAULT_WARNING_THRESHOLD` | `40` | Default warning threshold |
| `DEFAULT_MAX_CONTEXT_MESSAGES` | `8` | Recent messages sent to the model |
| `MAXIMUM_ALLOWED_MESSAGES` | `100` | Request-size safety limit |
| `API_KEY` | empty | Optional caller authentication |
| `CORS_ORIGINS` | `*` | Allowed browser origins |
| `WARM_MODEL_ON_STARTUP` | `false` | Load the model during API startup |

## Make the API available to anyone

For a real public endpoint:

1. Deploy this repository on a machine that can run Ollama and the model.
2. Prefer a suitable GPU for usable response times.
3. Put the FastAPI service behind HTTPS.
4. Set a strong `API_KEY`.
5. Restrict `CORS_ORIGINS`.
6. Do not expose port `11434` publicly.
7. Add gateway-level rate limiting and request-size limits.
8. Monitor latency, memory and model availability.

A GitHub repository alone gives everyone the code. A deployed server gives
everyone a URL they can connect to.

## Publish this folder to GitHub

Install and authenticate GitHub CLI, then run from the repository folder:

```powershell
git init
git add .
git commit -m "Initial public release"
git branch -M main

gh repo create ai-negativity-detection-agent `
  --public `
  --source=. `
  --remote=origin `
  --push
```

Alternatively, create an empty repository on GitHub and run:

```powershell
git init
git add .
git commit -m "Initial public release"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/ai-negativity-detection-agent.git
git push -u origin main
```

Do not initialize the remote repository with another README, `.gitignore` or
license when pushing this already prepared project.

## Privacy

Conversation text may contain sensitive information. This service does not log
raw messages by default, but the text is sent to the configured Ollama host.
Review your data-retention, access-control and deployment policies before using
the API with real customer conversations.

## Limitations

- AI emotional assessment is probabilistic and cannot be guaranteed perfect.
- Scores can vary across models and model versions.
- The service detects conversational negativity; it does not make legal,
  disciplinary, medical or safety decisions.
- High-risk decisions should include human review and domain-specific controls.

## License

MIT
