# Security Policy

## Public deployment requirements

- Set a strong `API_KEY`.
- Use HTTPS through a reverse proxy or managed platform.
- Restrict `CORS_ORIGINS`.
- Do not expose the Ollama port publicly.
- Do not log raw conversation messages.
- Add rate limiting at the gateway or reverse proxy.
- Keep dependencies and container images updated.
- Treat conversation text as potentially sensitive data.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting feature when enabled.
Do not post secrets, personal information or exploit details in a public issue.
