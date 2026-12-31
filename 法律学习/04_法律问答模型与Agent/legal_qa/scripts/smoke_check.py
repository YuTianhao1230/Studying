"""Real-seed engineering smoke check; this is not a legal accuracy benchmark."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from legalqa.agent import Agent
from legalqa.corpus import Corpus
from legalqa.retrieval import Retriever
from legalqa.tools import Tools

parser = argparse.ArgumentParser()
parser.add_argument("--db", type=Path, required=True)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
args = parser.parse_args()
corpus = Corpus(args.db, args.root)
retriever = Retriever(corpus)
agent = Agent(corpus, retriever)
failures = {key: corpus.live_integrity(corpus.get(key)) for key in corpus.articles}
assert not any(failures.values()), failures
queries = ["公司口头让我明天不用来了，能拿多少赔偿？", "网购衣服收到五天可以无理由退货吗？",
           "退租后房东不退押金怎么办？", "朋友借钱不还，只有转账记录该怎么办？"]
results = []
for question in queries:
    response = agent.ask({"question": question})
    assert response["verification"]["citation_hard_checks_passed"]
    assert response["mode"] == "evidence_only" and not response["claims"]
    assert len(response["questions"]) <= 3
    results.append({"question": question, "status": response["status"], "topic": response["topic"],
                    "citations": [[c["law_title"], c["article_number"]] for c in response["citations"]],
                    "elapsed_ms": response["trace"]["elapsed_ms"]})
tools = Tools(corpus, retriever)
base = {"full_years": 2, "remaining_months": 5, "remaining_days": 0,
        "monthly_average": "10000", "local_annual_monthly_average": "8000",
        "eligibility_assumption": True, "pre_2008_service": False}
amounts = []
for inputs, expected in ((base, "25000.00"), (base | {"remaining_months": 6}, "30000.00"),
                         (base | {"full_years": 20, "monthly_average": "30000"}, "288000.00")):
    result = tools.call("calculate_amount", formula_id="labor_article47_hypothetical", inputs=inputs, snapshot_id=corpus.snapshot_id)
    assert result["amount"] == expected, result
    amounts.append({"inputs": inputs, "amount": result["amount"], "status": result["status"]})
unknown = tools.call("calculate_amount", formula_id="labor_article47_hypothetical", inputs=base | {"pre_2008_service": True}, snapshot_id=corpus.snapshot_id)
assert unknown["status"] == "unknown" and unknown["amount"] is None
try:
    tools.call("calculate_amount", formula_id="labor_article47_hypothetical", inputs=base | {"monthly_average": "NaN"}, snapshot_id=corpus.snapshot_id)
    raise AssertionError("NaN accepted")
except ValueError:
    pass
print(json.dumps({"scope": "工程烟测，不是法律正确性评分", "snapshot_id": corpus.snapshot_id,
                  "indexed_articles_rechecked": len(corpus.articles), "queries": results,
                  "amount_arithmetic": amounts, "pre_2008_service": "unknown", "nonfinite_amount": "rejected"},
                 ensure_ascii=False, indent=2))
