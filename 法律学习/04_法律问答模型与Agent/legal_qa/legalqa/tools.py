"""Read-only tools and bounded arithmetic. No shell, SQL, or URL tool exists."""

from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from .validation import applicability, citation, validate_citation


class Tools:
    def __init__(self, corpus, retriever, max_calls=6):
        self.corpus, self.retriever = corpus, retriever
        self.max_calls, self.calls = max_calls, []
        self.registry = {"search_norms": self.search_norms, "get_articles": self.get_articles,
                         "check_applicability": self.check_applicability, "validate_answer": self.validate_answer,
                         "search_cases": self.search_cases, "calculate_deadline": self.calculate_deadline,
                         "calculate_amount": self.calculate_amount}

    def call(self, name, **params):
        if name not in self.registry:
            raise ValueError("unknown_tool")
        if len(self.calls) >= self.max_calls:
            raise ValueError("tool_budget_exhausted")
        self.calls.append({"name": name, "status": "started"})
        try:
            result = self.registry[name](**params)
            self.calls[-1]["status"] = "completed"
            return result
        except Exception:
            self.calls[-1]["status"] = "failed"
            raise

    def search_norms(self, query, topic=None, snapshot_id=None, top_k=6):
        return self.retriever.search(query, top_k=top_k, topic=topic, snapshot_id=snapshot_id)

    def get_articles(self, article_ids, snapshot_id):
        self.corpus.check_snapshot(snapshot_id)
        if not isinstance(article_ids, list) or not 1 <= len(article_ids) <= 6 or any(not isinstance(i, str) for i in article_ids):
            raise ValueError("article_ids_must_be_1_to_6_strings")
        return [citation(self.corpus, article_id) for article_id in article_ids]

    def check_applicability(self, article_ids, facts, snapshot_id):
        self.corpus.check_snapshot(snapshot_id)
        return {key: applicability(self.corpus.get(key), facts) for key in article_ids}

    def validate_answer(self, citations, snapshot_id):
        self.corpus.check_snapshot(snapshot_id)
        return [validate_citation(self.corpus, item) for item in citations]

    def search_cases(self, issue, snapshot_id):
        self.corpus.check_snapshot(snapshot_id)
        return {"status": "unknown", "cases": [],
                "reason": "已登记发布页；逐案事实、裁判日期及结果尚未审阅入库。"}

    def calculate_deadline(self, rule_id, inputs, snapshot_id):
        self.corpus.check_snapshot(snapshot_id)
        return {"status": "unknown", "deadline": None,
                "reason": "尚无经审阅的期限规则、送达及中止中断配置；不能输出法定截止日期。"}

    def calculate_amount(self, formula_id, inputs, snapshot_id):
        self.corpus.check_snapshot(snapshot_id)
        if formula_id != "labor_article47_hypothetical":
            return {"status": "unknown", "amount": None, "reason": "unknown_formula"}
        keys = {"full_years", "remaining_months", "remaining_days", "monthly_average", "local_annual_monthly_average", "eligibility_assumption", "pre_2008_service"}
        if not isinstance(inputs, dict) or set(inputs) != keys:
            raise ValueError("amount_inputs_mismatch")
        if inputs["eligibility_assumption"] is not True or inputs["pre_2008_service"] is not False:
            return {"status": "unknown", "amount": None, "reason": "需先确定补偿情形并核对2008年前工龄的过渡规则。"}
        for key, limit in (("full_years", 100), ("remaining_months", 11), ("remaining_days", 31)):
            if type(inputs[key]) is not int or not 0 <= inputs[key] <= limit:
                raise ValueError("invalid_duration:"+key)
        amounts = []
        for key in ("monthly_average", "local_annual_monthly_average"):
            if not isinstance(inputs[key], str):
                raise ValueError("amount_requires_decimal_string")
            try:
                value = Decimal(inputs[key])
            except InvalidOperation as error:
                raise ValueError("invalid_decimal") from error
            if not value.is_finite() or not 0 < value <= Decimal("1000000000"):
                raise ValueError("invalid_amount")
            amounts.append(value)
        refs = [a["article_id"] for a in self.corpus.articles.values()
                if a["law_title"] == "中华人民共和国劳动合同法" and a["article_number"] == 47]
        if len(refs) != 1 or self.corpus.live_integrity(self.corpus.get(refs[0])):
            return {"status": "unknown", "amount": None, "reason": "formula_source_unverified"}
        years = Decimal(inputs["full_years"])
        months, days = inputs["remaining_months"], inputs["remaining_days"]
        years += Decimal(1) if months >= 6 else Decimal("0.5") if months or days else Decimal(0)
        monthly, local = amounts
        capped = monthly > local * 3
        if capped:
            monthly, years = local * 3, min(years, Decimal(12))
        amount = (monthly * years).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return {"status": "conditional_arithmetic", "amount": str(amount), "currency": "CNY",
                "formula": "monthly_base * compensation_months", "monthly_base": str(monthly),
                "compensation_months": str(years), "high_salary_cap_applied": capped,
                "citations": [citation(self.corpus, refs[0])],
                "assumptions": ["假定属于应支付经济补偿的情形，且工龄均在2008年起。",
                                "月工资口径和当地上年度职工月平均工资由用户提供；未核定。",
                                "仅展示该假设下的算术结果；不判断违法解除、补偿资格或最终应付金额。"]}


FACT_FIELDS = {"region", "event_date", "relation", "contract", "service_duration", "monthly_salary",
               "termination_reason", "evidence", "procedure_stage", "purchase_channel", "received_date",
               "product_type", "contract_term", "deposit_amount", "termination_terms", "payment_record",
               "loan_agreement", "due_date", "requested_relief"}


def validate_request(request):
    if not isinstance(request, dict) or set(request)-{"question", "facts", "topic", "snapshot_id"}:
        raise ValueError("request_schema_mismatch")
    question = request.get("question")
    if not isinstance(question, str) or not question.strip() or len(question) > 8000:
        raise ValueError("question_must_be_1_to_8000_characters")
    facts = request.get("facts", {})
    if not isinstance(facts, dict) or set(facts)-FACT_FIELDS:
        raise ValueError("unknown_fact_fields")
    if any(not isinstance(value, str) or not value.strip() or len(value)>2000 for value in facts.values()):
        raise ValueError("facts_must_be_nonempty_strings_up_to_2000_characters")
    for key in ("event_date", "received_date", "due_date"):
        if key in facts:
            try:
                if date.fromisoformat(facts[key]).isoformat() != facts[key]:
                    raise ValueError()
            except ValueError as error:
                raise ValueError("date_requires_iso_format:"+key) from error
    if request.get("snapshot_id") is not None and not isinstance(request["snapshot_id"], str):
        raise ValueError("invalid_snapshot_id")
    if request.get("topic") is not None and not isinstance(request["topic"], str):
        raise ValueError("invalid_topic")
    return question.strip(), facts
