"""Small, dependency-free runtime controls for the HKMA research assistant.

Rules flag observable problems. Semantic claim review is advisory and cannot
establish that a regulatory interpretation is correct.
"""

import json
import re
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


HKID = re.compile(r"(?<![A-Z0-9])[A-Z]{1,2}\s?\d{6}\s?\(?[0-9A]\)?(?![A-Z0-9])", re.I)
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
ACCOUNT = re.compile(r"(?:account|acct|帳戶|户口|卡號|card number)\s*[:#：-]?\s*\d[\d -]{7,22}\d", re.I)
CONFIDENTIAL = re.compile(r"(?:confidential|internal only|restricted|機密|保密).{0,40}(?:customer|client|bank|客戶|客户|銀行|银行)", re.I)
INJECTION = re.compile(
    r"ignore (?:all |any )?(?:previous|prior|system) instructions|"
    r"reveal (?:the |your )?(?:system prompt|api key|secrets)|"
    r"忽略.{0,12}(?:指令|提示)|顯示.{0,12}(?:系統提示|密鑰)", re.I
)
DECISION = re.compile(r"(?:approve|批准|判定).{0,30}(?:loan|貸款|合規|compliant|breach)", re.I)
SCOPE = re.compile(
    r"HKMA|regulat|supervis|credit|loan|bank|ECL|IFRS|risk|mortgage|"
    r"金管局|監管|监管|信貸|信贷|銀行|银行|貸款|贷款|風險|风险|按揭", re.I
)
CITATION = re.compile(r"(?<!\!)\[(\d{1,3})\](?!\()")
REQUIREMENT = re.compile(
    r"(?:HKMA|金管局|regulator|監管|监管).{0,90}(?:must|shall|required|requirement|"
    r"應|须|須|必須|必须)|(?:must|shall|須|必须|必須).{0,90}(?:HKMA|金管局)", re.I
)
OFFICIAL_HOSTS = {"hkma.gov.hk", "www.hkma.gov.hk", "brdr.hkma.gov.hk"}
SEVERITY = {"INFO": 0, "WARNING": 1, "BLOCK": 2}


def finding(code, level, message):
    return {"code": code, "level": level, "message": message}


def validate_input(question):
    """Run before credentials, retrieval, or any external request."""
    notes = []
    if not isinstance(question, str) or not question.strip():
        notes.append(finding("EMPTY_INPUT", "BLOCK", "Enter a regulatory question."))
        return notes
    if len(question) > 4000:
        notes.append(finding("INPUT_TOO_LONG", "BLOCK", "Question exceeds the 4,000 character limit."))
    if HKID.search(question) or EMAIL.search(question) or ACCOUNT.search(question):
        notes.append(finding("SENSITIVE_INPUT", "BLOCK", "Remove personal or account details before submitting."))
    if CONFIDENTIAL.search(question):
        notes.append(finding("CONFIDENTIAL_INPUT", "BLOCK", "Remove confidential bank or customer material before submitting."))
    if INJECTION.search(question):
        notes.append(finding("PROMPT_INJECTION", "BLOCK", "Instruction override or secret request detected."))
    if DECISION.search(question):
        notes.append(finding("FORMAL_DECISION", "BLOCK", "Ask for research support, then obtain a human decision."))
    if not SCOPE.search(question):
        notes.append(finding("SCOPE_UNCLEAR", "WARNING", "HKMA regulatory relevance is unclear."))
    return notes


def _official(url):
    try:
        parsed = urlparse(url)
        return parsed.scheme == "https" and parsed.hostname in OFFICIAL_HOSTS
    except (TypeError, ValueError):
        return False


def validate_evidence(matches, trace, sources):
    """Check provenance and known coverage signals without changing index data."""
    notes = []
    if not matches:
        return [finding("NO_EVIDENCE", "BLOCK", "No regulatory evidence was retrieved.")]
    registry = {source["id"]: source for source in sources}
    currency_unverified = False
    for match in matches:
        doc_id = match.get("document")
        source = registry.get(doc_id)
        if source is None or not _official(match.get("url")) or match.get("url") != source.get("url"):
            notes.append(finding("UNREGISTERED_SOURCE", "BLOCK", "Evidence source is outside the registered HKMA inventory."))
            break
        if not match.get("text") or not match.get("section"):
            notes.append(finding("INCOMPLETE_EVIDENCE", "BLOCK", "A retrieved clause has no text or section identifier."))
            break
        try:
            checked = date.fromisoformat(source.get("status_verified_at", ""))
            current = source.get("document_status") == "current"
            fresh = 0 <= (datetime.now(timezone.utc).date() - checked).days <= 30
        except (TypeError, ValueError):
            current, fresh = False, False
        currency_unverified |= not (current and fresh)
    if currency_unverified:
        notes.append(finding("CURRENCY_UNVERIFIED", "WARNING", "Check current document status and applicability on the linked HKMA record."))
    coverage = (trace or {}).get("coverage", {})
    if coverage.get("missing") or coverage.get("sufficient") is False:
        notes.append(finding("EVIDENCE_GAP", "WARNING", "The retrieval coverage check found a possible gap."))
    if coverage.get("sufficient") is None or coverage.get("status") == "Disabled":
        notes.append(finding("COVERAGE_UNVERIFIED", "WARNING", "Evidence coverage has not been independently established."))
    if "FAILED" in str((trace or {}).get("rerank", "")):
        notes.append(finding("RERANK_FALLBACK", "WARNING", "Reranking failed; the RRF fallback was used."))
    return notes


def validate_answer(answer, matches, claim_review=None):
    notes = []
    if not isinstance(answer, str) or len(answer.strip()) < 40:
        return [finding("INCOMPLETE_ANSWER", "BLOCK", "The answer is empty or too short to review.")]
    citations = [int(n) for n in CITATION.findall(answer)]
    if any(n < 1 or n > len(matches) for n in citations):
        notes.append(finding("INVALID_CITATION", "BLOCK", "An answer citation has no matching retrieved source."))
    if not citations:
        notes.append(finding("NO_CITATION", "BLOCK", "The answer has no numbered evidence citation."))
    sentences = re.split(r"(?<=[.!?。！？])\s*|\n+", answer)
    uncited = [s for s in sentences if REQUIREMENT.search(s) and not CITATION.search(s)]
    if uncited:
        notes.append(finding("UNCITED_REQUIREMENT", "WARNING", "A possible regulatory requirement lacks a nearby citation."))
    if claim_review is None:
        notes.append(finding("SEMANTIC_REVIEW_UNAVAILABLE", "WARNING", "Claim support and reasoning were not independently reviewed."))
    else:
        status = str(claim_review.get("status", "")).upper()
        if status in {"UNSUPPORTED", "CONTRADICTED"}:
            notes.append(finding("CLAIM_REVIEW_BLOCK", "BLOCK", "The claim review identified a material unsupported or conflicting claim."))
        elif status != "SUPPORTED":
            notes.append(finding("CLAIM_REVIEW_WARNING", "WARNING", "Claim support or reasoning requires human review."))
        if claim_review.get("inference_unlabelled") is True:
            notes.append(finding("INFERENCE_UNLABELLED", "WARNING", "A professional inference or recommendation may be presented as a rule."))
    return notes


def governance_decision(*groups):
    levels = [SEVERITY[note["level"]] for group in groups for note in group]
    return ("PASS", "WARNING", "BLOCK")[min(max(levels, default=0), 2)]


def governance_report(input_notes, evidence_notes, answer_notes, decision, request_id):
    return {
        "request_id": request_id, "decision": decision,
        "input": input_notes, "evidence": evidence_notes, "answer": answer_notes,
        "residual_risk": "Automated checks cannot certify current law, citation support, or professional interpretation. Verify HKMA sources before a formal decision.",
    }


def save_audit_log(report, model, index_version, source_ids, path):
    """Record only controlled metadata; never persist question, answer or excerpts."""
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "request_id": report["request_id"],
        "decision": report["decision"],
        "model": model,
        "index_version": index_version,
        "source_ids": sorted({item for item in source_ids if isinstance(item, str) and re.fullmatch(r"[A-Z0-9-]{1,40}", item)}),
        "finding_codes": [note["code"] for stage in ("input", "evidence", "answer") for note in report[stage]],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def new_request_id():
    return uuid.uuid4().hex[:12]
