"""Exact citation checks. Claim applicability remains explicitly unknown."""

from .corpus import body_hash

FIELDS = ("article_id", "version_id", "law_title", "article_number", "paragraphs",
          "source_page", "body_sha256", "hash_algorithm", "source_sha256")


def citation(corpus, article_id):
    article = corpus.get(article_id)
    return {**{field: article[field] for field in FIELDS}, "snapshot_id": corpus.snapshot_id,
            "source_verified_at": article["source_verified_at"],
            "parse_method": article["parse_proof"].get("method")}


def validate_citation(corpus, candidate):
    errors = []
    try:
        corpus.check_snapshot(candidate.get("snapshot_id"))
        if candidate.get("snapshot_id") != corpus.snapshot_id:
            errors.append("snapshot_missing")
        article = corpus.get(candidate.get("article_id"))
    except (ValueError, TypeError) as error:
        return {"passed": False, "errors": [str(error)]}
    for field in FIELDS:
        if type(candidate.get(field)) is not type(article[field]) or candidate.get(field) != article[field]:
            errors.append("citation_field_mismatch:" + field)
    if isinstance(candidate.get("paragraphs"), list) and all(isinstance(p, str) for p in candidate["paragraphs"]):
        if body_hash(candidate["paragraphs"]) != article["body_sha256"]:
            errors.append("citation_body_hash_mismatch")
    errors.extend(corpus.live_integrity(article))
    return {"passed": not errors, "errors": errors}


def applicability(article, facts):
    event_date = facts.get("event_date")
    effective_date = article["version"].get("effective_date")
    notes = ["尚未完成人工版本沿革、时间效力与事实适用复核。"]
    if not event_date:
        notes.append("缺少相关行为或权利义务形成日期。")
    elif effective_date and event_date < effective_date:
        notes.append("事件早于该版本施行日；需补历史版本及过渡规定。")
    return {"status": "unknown", "event_date": event_date, "effective_date": effective_date,
            "reasons": notes, "temporal_rule_refs": []}


def validate_draft(draft, allowed_ids):
    """No model can self-certify claim support or inject new citations."""
    errors = []
    if not isinstance(draft, dict) or set(draft) != {"claims", "questions", "evidence_to_keep", "next_steps"}:
        return {"passed": False, "errors": ["draft_schema_mismatch"]}
    for field in ("questions", "evidence_to_keep", "next_steps"):
        value = draft[field]
        if not isinstance(value, list) or len(value) > 10 or any(not isinstance(s, str) or len(s) > 1500 for s in value):
            errors.append("invalid_draft_field:"+field)
    claims = draft["claims"]
    if not isinstance(claims, list) or len(claims) > 8:
        errors.append("invalid_claims")
    else:
        for claim in claims:
            if not isinstance(claim, dict) or set(claim) != {"text", "article_ids", "conditions"}:
                errors.append("claim_schema_mismatch")
                continue
            if not isinstance(claim["text"], str) or not 1 <= len(claim["text"]) <= 2000:
                errors.append("invalid_claim_text")
            ids = claim["article_ids"]
            if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in allowed_ids for i in ids):
                errors.append("claim_unknown_or_missing_evidence")
            if not isinstance(claim["conditions"], list) or not claim["conditions"] or any(not isinstance(c, str) or len(c)>1000 for c in claim["conditions"]):
                errors.append("claim_conditions_missing")
    return {"passed": not errors, "errors": errors}
