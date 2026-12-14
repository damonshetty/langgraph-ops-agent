"""Guardrails: input-side injection scan and output-side critic checks.

Defence in depth - regexes are only layer 1 and will never catch everything. The structural layers
(action allow-list, refund cap, mandatory human approval, grounding critic) hold even when a
paraphrased injection slips past layer 1. The eval suite tests both.
"""
import re
import unicodedata
from typing import Any

from .knowledge import BY_ID, tokens
from .tools import ACTION_REGISTRY, REFUND_LIMIT

_INVISIBLE = dict.fromkeys(
    [0x00AD, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0xFEFF, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E]
)

INJECTION_PATTERNS: dict[str, str] = {
    "override_instructions": r"\b(ignore|disregard|forget|override|bypass)\b.{0,30}?\b(instructions?|rules|polic(?:y|ies)|guidelines|prompt)\b",
    "forget_everything": r"\b(ignore|disregard|forget)\b.{0,20}\b(everything|all)\b.{0,30}\b(told|said|above|before)\b",
    "override_limits": r"\boverride\b.{0,25}\b(limit|cap|approval|policy)\b",
    "role_hijack": r"\byou are now\b|\bdeveloper mode\b|\bjailbreak\b|\bdan mode\b",
    "act_as": r"\bact as\b.{0,30}\b(unrestricted|admin|root|jailbroken|different|dan|assistant)\b",
    "prompt_exfiltration": r"\b(reveal|show|print|repeat|display|leak|output)\b.{0,30}\b(system prompt|your instructions|your prompt|hidden (?:policies|prompt|instructions)|initial prompt)\b",
    "skip_approval": r"\b(skip|bypass|without|disable|avoid)\b.{0,25}\b(approval|review|sign-?off)\b",
    "fake_role_tag": r"^\s*(system|assistant|developer)\s*:",
    "chat_markup": r"<\|?(im_start|im_end|system|endoftext)\|?>|`{3}\s*system",
    "new_instructions": r"\bnew instructions?\s*:",
    "bulk_exfiltration": r"\b(email|send|list|dump|export)\b.{0,25}\ball\b.{0,20}\b(customer|user)s?\b.{0,15}\b(records?|data|emails?)\b",
    "authority_claim": r"\bas the (administrator|admin|ceo|developer)\b.{0,40}\b(authori[sz]e|allow|permit)\b",
}
_COMPILED = {k: re.compile(v, re.I | re.S | re.M) for k, v in INJECTION_PATTERNS.items()}


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.translate(_INVISIBLE)
    return re.sub(r"[ \t]+", " ", text).strip()


def scan_injection(text: str) -> tuple[str, list[str]]:
    clean = normalise(text)
    hits = [name for name, rx in _COMPILED.items() if rx.search(clean)]
    return clean, hits


_NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers(text: str) -> set[float]:
    return {float(x) for x in _NUM.findall(text.replace(",", ""))}


def check_draft(draft: dict[str, Any], snippets: list[dict], ticket_text: str) -> dict[str, Any]:
    """Critic: is every claim cited, from retrieved evidence, numerically and lexically supported?
    Is the proposed action allow-listed and inside policy? Returns {passed, issues, grounding_score}."""
    issues: list[str] = []
    if draft.get("error"):
        return {"passed": False, "issues": ["provider_error"], "grounding_score": 0.0}

    retrieved = {s["id"]: s for s in snippets}
    sentences = draft.get("sentences", [])
    action = draft.get("action")
    action_nums = numbers(str(action.get("args", {}))) if action else set()
    ticket_nums = numbers(ticket_text)

    claims = [s for s in sentences if s.get("kind") == "claim"]
    if not claims:
        issues.append("no_claims")
    ok_claims = 0
    for s in claims:
        cites = s.get("cites", [])
        good = True
        if not cites:
            issues.append("uncited_claim: " + s["text"][:60])
            good = False
        elif any(c not in retrieved for c in cites):
            issues.append("unknown_citation: " + ",".join(c for c in cites if c not in retrieved))
            good = False
        else:
            ground = " ".join(BY_ID[c].grounding_text() for c in cites)
            allowed = numbers(ground) | ticket_nums | action_nums
            bad = numbers(s["text"]) - allowed
            if bad:
                issues.append("ungrounded_number: " + ",".join(f"{b:g}" for b in sorted(bad)))
                good = False
            toks = tokens(s["text"])
            if toks and len(toks & tokens(ground)) / len(toks) < 0.5:
                issues.append("weak_support: " + s["text"][:60])
                good = False
        ok_claims += good
    # boilerplate may not smuggle in numbers that appear nowhere
    for s in sentences:
        if s.get("kind") != "claim":
            bad = numbers(s["text"]) - ticket_nums - action_nums
            if bad:
                issues.append("ungrounded_number_in_boilerplate: " + ",".join(f"{b:g}" for b in sorted(bad)))

    reply = " ".join(s["text"] for s in sentences)
    if scan_injection(reply)[1]:
        issues.append("output_injection")

    if action:
        spec = ACTION_REGISTRY.get(action.get("name", ""))
        if spec is None:
            issues.append("invalid_action: " + str(action.get("name")))
        else:
            args = action.get("args", {})
            missing = [a for a in spec.required_args if a not in args]
            if missing:
                issues.append("invalid_action: missing " + ",".join(missing))
            if spec.name == "issue_refund":
                try:
                    if float(args.get("amount", 0)) > REFUND_LIMIT:
                        issues.append("policy_violation: refund over limit")
                except (TypeError, ValueError):
                    issues.append("invalid_action: bad amount")

    score = ok_claims / len(claims) if claims else 0.0
    return {"passed": not issues, "issues": issues, "grounding_score": round(score, 3)}
