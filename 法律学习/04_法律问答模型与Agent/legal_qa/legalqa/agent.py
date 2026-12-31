"""Deterministic, bounded single-agent workflow with transparent evidence-only mode."""

import time
import uuid

from .retrieval import TOPICS, detect_topic
from .tools import Tools, validate_request
from .validation import validate_draft

REQUIRED = {"labor": ("event_date", "termination_reason", "service_duration", "monthly_salary", "evidence"),
            "rental": ("event_date", "contract_term", "termination_terms", "evidence"),
            "consumer": ("event_date", "purchase_channel", "product_type", "evidence"),
            "loan": ("event_date", "loan_agreement", "payment_record", "due_date")}
LABELS = {"event_date": "相关事件发生日期", "termination_reason": "公司说明的解除或处理理由",
          "service_duration": "入职日期与连续工作时间", "monthly_salary": "解除前十二个月平均工资口径",
          "evidence": "已有合同、聊天、通知、付款等证据", "contract_term": "合同期限和目前履行情况",
          "termination_terms": "退租、押金及提前解除的约定", "purchase_channel": "购买渠道和收货日期",
          "product_type": "商品或服务类型及退款原因", "loan_agreement": "借款约定及证明材料",
          "payment_record": "交付借款的付款记录", "due_date": "约定还款日期"}


def missing_facts(question, topic, facts):
    fields = ["event_date"]
    if topic == "labor" and any(term in question for term in ("辞退", "解除", "赔偿", "补偿", "不用来了")):
        fields = REQUIRED[topic]
    elif topic in ("rental", "consumer", "loan"):
        fields = REQUIRED[topic]
    return [field for field in fields if field not in facts]


class Agent:
    def __init__(self, corpus, retriever, model=None):
        self.corpus, self.retriever, self.model = corpus, retriever, model

    def ask(self, request):
        start = time.monotonic()
        question, facts = validate_request(request)
        self.corpus.check_snapshot(request.get("snapshot_id"))
        topic = request.get("topic") or detect_topic(question)
        if topic is not None and topic not in TOPICS:
            raise ValueError("unknown_topic")
        states = ["received", "facts_checked"]
        missing = missing_facts(question, topic, facts)
        questions = [f"请补充{LABELS[field]}。" for field in missing[:3]]
        tools = Tools(self.corpus, self.retriever)
        hits = tools.call("search_norms", query=question, topic=topic, snapshot_id=self.corpus.snapshot_id)
        states.append("retrieved")
        ids = [hit["article"]["article_id"] for hit in hits]
        citations, checks, application = [], [], {}
        if ids:
            citations = tools.call("get_articles", article_ids=ids, snapshot_id=self.corpus.snapshot_id)
            application = tools.call("check_applicability", article_ids=ids, facts=facts, snapshot_id=self.corpus.snapshot_id)
            checks = tools.call("validate_answer", citations=citations, snapshot_id=self.corpus.snapshot_id)
        states.append("citations_checked")
        all_passed = bool(checks) and all(check["passed"] for check in checks)
        draft, draft_check, model_errors = None, None, []
        if self.model and all_passed:
            evidence = {"question": question, "facts": facts, "missing_facts": missing,
                        "citations": citations, "applicability": application}
            for attempt in range(2):
                states.append("drafted" if not attempt else "draft_repaired")
                try:
                    candidate = self.model.draft(evidence, repair_errors=model_errors or None)
                    draft_check = validate_draft(candidate, set(ids))
                    if draft_check["passed"]:
                        draft = candidate
                        break
                    model_errors = draft_check["errors"]
                except (ValueError, RuntimeError, OSError) as error:
                    model_errors = [str(error)]
            # Recheck raw files after generation; no changed original can be emitted as verified.
            checks = tools.call("validate_answer", citations=citations, snapshot_id=self.corpus.snapshot_id)
            all_passed = all(check["passed"] for check in checks)
            if not all_passed:
                draft = None
        states.append("verified")
        output_citations = [item for item, check in zip(citations, checks) if check["passed"]]
        claims = []
        if draft:
            for index, claim in enumerate(draft["claims"], 1):
                claims.append({**claim, "claim_id": f"claim-{index}", "support_status": "unknown",
                               "uncertainty": "引用和结构检查通过；构成要件、例外、时间效力和结论支持尚未独立确认。"})
            questions = list(dict.fromkeys(questions + draft["questions"]))[:3]
        status = "insufficient_evidence" if not all_passed else "needs_facts" if missing else "conditional_analysis" if draft else "evidence_only"
        states.append("responded")
        return {"request_id": str(uuid.uuid4()), "status": status,
                "mode": "model_assisted" if draft else "evidence_only",
                "summary": "已找到候选法条；请先补充会影响判断的事实。" if missing and all_passed else
                           "已生成待核实的条件分析。" if draft else
                           "已返回完整候选法条，当前未生成法律结论。" if all_passed else
                           "当前没有通过原件与引用核验的充分依据。",
                "question": question, "topic": topic,
                "facts": {key: {"value": value, "provenance": "user_provided", "verification": "not_independently_verified"} for key, value in facts.items()},
                "missing_facts": missing, "questions": questions, "claims": claims,
                "evidence_to_keep": draft["evidence_to_keep"] if draft else [],
                "next_steps": draft["next_steps"] if draft else [],
                "citations": output_citations, "applicability": application,
                "verification": {"citation_hard_checks_passed": all_passed, "citation_checks": checks,
                                 "draft_schema_check": draft_check, "claim_support": "unknown",
                                 "legal_review": "pending", "model_errors": model_errors},
                "retrieval": [{key: value for key, value in hit.items() if key != "article"} |
                              {"article_id": hit["article"]["article_id"]} for hit in hits],
                "snapshot_id": self.corpus.snapshot_id, "seed_checked_date": self.corpus.report["seed_checked_date"],
                "trace": {"states": states, "tools": tools.calls, "elapsed_ms": round((time.monotonic()-start)*1000, 2)},
                "limitations": ["知识库是已登记来源的历史选编，尚未全面在线复核现行法规。",
                                "原文及引用精确匹配不证明法律结论正确。",
                                "已登记案例发布页尚未作为逐案证据使用。"]}
