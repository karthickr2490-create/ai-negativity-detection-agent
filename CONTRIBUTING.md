# Contributing

Thank you for contributing.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Checks

```bash
ruff check .
pytest
```

## Pull requests

1. Create a focused branch.
2. Add or update tests.
3. Do not add hardcoded negative-word lists.
4. Do not log raw conversation content.
5. Explain any changes to the public input or output schema.
