# SupportPilot AI 2.0

An AI-powered customer support platform built using FastAPI,
PostgreSQL, Retrieval-Augmented Generation (RAG), AWS Bedrock,
and LangGraph.

## Project Overview

SupportPilot AI helps automate customer support workflows
while keeping sensitive business decisions under human control.

The system can:
- Create, retrieve, and update customer support tickets.
- Retrieve relevant information from company knowledge documents.
- Generate grounded responses using Amazon Bedrock.
- Classify customer requests and route them using LangGraph.
- Pause refund workflows for human approval or rejection.
- Record reviewer decisions in PostgreSQL.
- Process knowledge-document ingestion using AWS services.

## Technology Stack

### Backend
- Python 3.11
- FastAPI
- Pydantic
- SQLAlchemy

### Database and RAG
- PostgreSQL
- pgvector
- SentenceTransformers
- Document chunking and semantic search

### Generative AI
- Amazon Bedrock (Amazon Nova Lite)
- LangGraph
- Retrieval-Augmented Generation

### AWS
- Amazon S3
- Amazon SQS
- AWS Lambda
- Amazon Bedrock
- AWS IAM
- Amazon SageMaker (experiment pending managed training)

### DevOps
- Docker
- Docker Compose
- GitHub Actions
- GitHub Container Registry (GHCR)

## System Architecture

Customer Request
       |
       v
FastAPI Backend
       |
       v
LangGraph Agent
       |
       +-- Knowledge Question
       |       |
       |       v
       |   pgvector Search
       |       |
       |       v
       |   AWS Bedrock
       |       |
       |       v
       |   Grounded Answer + Citations
       |
       +-- Ticket Management
       |       |
       |       v
       |   PostgreSQL
       |
       +-- Refund Action
               |
               v
           Human Review
               |
               v
        Approve / Reject
               |
               v
        PostgreSQL Audit

Document ingestion uses S3, SQS, Lambda,
and a container-based ingestion worker.

## Key API Endpoints

| Endpoint | Description |
|---|---|
| GET /health | Application and database health |
| GET /tickets | Retrieve support tickets |
| POST /tickets | Create a support ticket |
| POST /knowledge/search | Semantic knowledge search |
| POST /rag/ask | Generate a grounded AI answer |
| POST /agent/chat | LangGraph customer support agent |
| POST /approvals/refunds | Start human refund review |
| POST /approvals/refunds/{thread_id}/decision | Record reviewer decision |

Additional ticket endpoints support individual lookups
and status updates.

## Local Deployment

Prerequisites:
- Docker Desktop
- Docker Compose
- Access to the private GHCR image
- A local .env file with required configuration

The .env file must provide:
- POSTGRES_PASSWORD
- SUPPORTPILOT_REVIEWER_KEY

For local AWS integration, configure a valid AWS profile.
Machine-specific settings belong in the ignored
compose.override.yaml file.

Start the application:

```powershell
docker compose config --quiet
docker compose up -d
```

Check application health:

```powershell
curl.exe http://127.0.0.1:8001/health
```

API documentation:

http://127.0.0.1:8001/docs

Note: The GHCR package is private and requires
appropriate GitHub package-read access.

## Testing and Evaluation

The GitHub Actions pipeline performs:
- Python syntax checks
- Docker image build
- 9 automated tests
- Docker image publication to GHCR

The separate RAG evaluation script checks:
- Expected policy terminology
- Citation presence
- Retrieved source evidence

Run the RAG baseline evaluation:

```powershell
python scripts/evaluate_rag.py
```

Initial evaluation: 2/2 refund scenarios passed.

Manual tests also covered:
- Refund-policy prompt-injection resistance
- LangGraph knowledge-question routing
- Human approval and rejection
- PostgreSQL approval audit persistence
- Duplicate decision prevention (HTTP 409)
- Reviewer authentication rejection (HTTP 403)
- Invalid input validation (HTTP 422)

These tests provide initial evidence of correctness,
not a comprehensive production reliability guarantee.

## Monitoring

FastAPI middleware records:
- HTTP method
- Request path
- Response status
- Request duration in milliseconds

Example:

API_REQUEST method=GET path=/health status=200 duration_ms=12.55

## SageMaker Experiment

A local ticket-priority classifier experiment has been completed.

Managed SageMaker training has not yet been completed
because of an AWS training-instance quota restriction.

## Current Limitations

- Deployment has been verified locally using Docker Compose.
- The human-approval API currently uses development API-key authentication.
- Approval audit failure recovery needs additional hardening.
- RAG evaluation needs a larger and more diverse dataset.
- Managed SageMaker training is pending quota approval.
- This project does not claim a production cloud deployment.

## Security

- Secrets are excluded from Git using .gitignore.
- Local AWS credentials are excluded from Docker builds.
- AWS credentials are not stored in application source code.
- Reviewer decisions require an authenticated development reviewer.
- Financial refunds are not executed automatically.

## Project Status

Core application, RAG, agent workflows, local deployment,
CI/CD, baseline evaluation, and request monitoring are implemented.

Final documentation and production-readiness checks are in progress.
