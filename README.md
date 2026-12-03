# fde-02-2: Citations, Grounding & Abstention

Companion repository for LearnAI.dev: FDE Roadmap, Module 02.2.

## What This Project Demonstrates

- Inline citations and abstention: Generates source-linked claims when retrieved chunks meet support thresholds and abstains cleanly when evidence is missing.
- Claim-level grounding verification: Validates that cited chunk IDs exist in retrieved evidence and lexically support each claim.
- Abstention quality evaluation: Measures abstention precision, abstention recall, hallucinated answer rate, and citation validity rate across answerable and unanswerable cases.

## Project Structure

```text
fde-02-2/
├── .github/
│   └── workflows/
│       └── pytest.yml
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── src/
│   └── fde_02_2/
│       ├── __init__.py
│       ├── evals.py
│       ├── grounding.py
│       └── schemas.py
└── tests/
    ├── test_evals.py
    └── test_grounding.py
