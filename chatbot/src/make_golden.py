"""Part of the Applied AI Portfolio (chatbot / make_golden).

Multi-turn golden conversations for the chatbot eval.

Built on the RAG assistant world facts (same fictitious TelcoNova world) so the final
turn's gold answer can be checked with RAG assistant's rule-based checker. Each turn:
  - q: what the user types
  - intent: expected router intent
  - entities: strings the standalone rewrite MUST contain (rule-based check)
  - gold: (final turns only) expected answer facts, RAG assistant format

No real subscriber or network records are used."""
# Applied AI Portfolio | chatbot | make_golden (synthetic TelcoNova data)
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data"

# Conversations: follow-ups with ellipsis/pronouns, small talk, out-of-scope.
CONVERSATIONS = [
    {
        "id": "conv01",
        "turns": [
            {"q": "What was the SME churn rate in March 2025?", "intent": "kb",
             "entities": ["SME", "March", "2025"]},
            {"q": "And in April?", "intent": "kb",
             "entities": ["SME", "April"], "gold_from": "April SME churn"},
        ],
    },
    {
        "id": "conv02",
        "turns": [
            {"q": "Which retention campaign targeted the Public sector?", "intent": "kb",
             "entities": ["Public"]},
            {"q": "Did it work?", "intent": "kb", "entities": ["campaign"]},
        ],
    },
    {
        "id": "conv03",
        "turns": [
            {"q": "How did the LARGE segment churn trend over 2025?", "intent": "kb",
             "entities": ["LARGE"]},
            {"q": "What about the SME segment?", "intent": "kb",
             "entities": ["SME", "churn"]},
        ],
    },
    {
        "id": "conv04",
        "turns": [
            {"q": "Hello!", "intent": "smalltalk"},
            {"q": "What can you do?", "intent": "smalltalk"},
            {"q": "What is TelcoNova's definition of gross churn?", "intent": "kb",
             "entities": ["gross churn"]},
        ],
    },
    {
        "id": "conv05",
        "turns": [
            {"q": "Write me a poem about cats.", "intent": "out_of_scope"},
            {"q": "Fine. What was the churn rate of the LARGE segment in June 2025?",
             "intent": "kb", "entities": ["LARGE", "June"]},
        ],
    },
    {
        "id": "conv06",
        "turns": [
            {"q": "How many network sites does TelcoNova have in the North?", "intent": "kb",
             "entities": ["North"]},
            {"q": "And in the South?", "intent": "kb", "entities": ["South", "sites"]},
        ],
    },
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "golden_conversations.json").write_text(
        json.dumps(CONVERSATIONS, indent=2), encoding="utf-8")
    n_turns = sum(len(c["turns"]) for c in CONVERSATIONS)
    print(f"wrote {len(CONVERSATIONS)} conversations ({n_turns} turns) -> {OUT/'golden_conversations.json'}")


if __name__ == "__main__":
    main()
