"""
POC: Cross-document payment-integrity verification with explainability.

Concept being proven:
    Given several documents from one patient's care episode plus the billed
    code(s), extract clinical evidence from each document, map findings to
    billing codes (synthetic dictionary), then use an LLM to RECONCILE evidence
    ACROSS documents and judge whether each billed code is supported /
    unsupported / has a documentation gap / is contradicted. Every verdict is
    traceable to the specific document text that justifies it.

Pipeline:
    1. Input: synthetic patient episode (multiple docs) + billed codes
    2. BERT NER: extract entities from EACH document
    3. Dictionary mapping: entities -> candidate billing codes
    4. LLM reconciliation + verification
    4.5 Post-checks: ground every quoted piece of evidence in source text,
        validate verdict coverage 
    5. Explainability output

"""

import re
import json
import difflib
from transformers import pipeline
import ollama
import sys


# CONFIG

NER_MODEL = "d4data/biomedical-ner-all"
NER_SCORE_THRESHOLD = 0.50      # entities below this confidence are treated as noise
QUOTE_GROUNDING_THRESHOLD = 0.85  # fraction of a quote that must match source text
ALLOWED_VERDICTS = {"supported", "unsupported", "documentation_gap", "contradiction"}

# Negation cues used as a cheap safety net during dictionary mapping.
NEGATION_CUES = (
    "no ", "not ", "without", "denies", "denied", "negative for",
    "ruled out", "rule out", "absence of", "no evidence of", "never",
)


# SYNTHETIC DATA
# Deliberately built to exercise the four
# behaviors the demo should show. In production, BILLING_DICTIONARY would be
# Cotiviti's proprietary coding-rules library.)

BILLING_DICTIONARY = {
    "appendectomy":            ("PROC-1001", "Appendectomy"),
    "cholecystectomy":         ("PROC-1002", "Gallbladder removal"),
    "colonoscopy":             ("PROC-1003", "Colonoscopy"),
    "chest x-ray":             ("PROC-1004", "Chest radiograph"),
    "knee arthroscopy":        ("PROC-1005", "Knee arthroscopy"),
}

EPISODES = [
    {
        "episode_id": "EP-001",   # CLEAN: documents agree and support the billed code
        "billed_codes": ["PROC-1001"],
        "documents": [
            {"doc_type": "procedure_note",
             "text": "Patient underwent laparoscopic appendectomy for acute appendicitis. "
                     "Procedure completed without complication."},
            {"doc_type": "discharge_summary",
             "text": "Post-operative recovery following appendectomy was uneventful. "
                     "Patient discharged in stable condition."},
        ],
    },
    {
        "episode_id": "EP-002",   # UNSUPPORTED: code billed that no document supports
        "billed_codes": ["PROC-1002"],
        "documents": [
            {"doc_type": "procedure_note",
             "text": "Diagnostic colonoscopy performed. No polyps identified."},
            {"doc_type": "discharge_summary",
             "text": "Patient tolerated colonoscopy well and was discharged the same day."},
        ],
    },
    {
        "episode_id": "EP-003",   # CONTRADICTION: documents disagree with each other
        "billed_codes": ["PROC-1005"],
        "documents": [
            {"doc_type": "procedure_note",
             "text": "Left knee arthroscopy performed for meniscal repair."},
            {"doc_type": "discharge_summary",
             "text": "No surgical procedure was performed during this admission. "
                     "Patient managed conservatively with physical therapy."},
        ],
    },
    {
        "episode_id": "EP-004",   # GAP: procedure referenced but no supporting procedure note
        "billed_codes": ["PROC-1004"],
        "documents": [
            {"doc_type": "discharge_summary",
             "text": "Imaging was reviewed during the stay. Patient discharged in good health."},
            {"doc_type": "claims_correspondence",
             "text": "Claim submitted for chest x-ray performed on admission."},
        ],
    },
]


# SHARED HELPERS

def _normalize(text):
    """Lowercase and collapse whitespace. Used for robust text comparison."""
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _contains_finding(text_lower, finding):
    """
    Word-boundary match of a (possibly multi-word) finding against text.
    Avoids the substring false positives of the original (e.g. a finding that
    is a fragment of a longer word).
    """
    return re.search(r"\b" + re.escape(finding) + r"\b", text_lower) is not None


def _is_negated(text_lower, finding):
    """
    First check for if the finding is preceded by a negation cue within a short
    window. Catches single-document false positives like
    "no appendectomy was performed". This keeps obviously
    negated findings from being proposed as positive evidence.
    """
    m = re.search(r"\b" + re.escape(finding) + r"\b", text_lower)
    if not m:
        return False
    window = text_lower[max(0, m.start() - 40):m.start()]
    return any(cue in window for cue in NEGATION_CUES)


# STEP 2 -- Named Entity Recognition (NER) using a biomedical BERT model

def load_ner():
    return pipeline("ner", model=NER_MODEL, aggregation_strategy="max")


def extract_entities(ner, text):
    """
    Run NER on one document's text.
    Returns a list of dicts: {"span": str, "label": str, "score": float}
    A failure on one document yields [] rather than aborting the episode.
    """
    if not text or not text.strip():
        return []
    try:
        raw = ner(text)
    except Exception as e:                      
        print(f"    [warn] NER failed on a document: {e}")
        return []
    return [
        {"span": e["word"], "label": e["entity_group"], "score": float(e["score"])}
        for e in raw
    ]


# STEP 3 -- DICTIONARY MAPPING
# Uses the NER entities and the confidence score, plus word-boundary matching and a negation guard.

def _entity_support(finding, entities):
    """
    Secondary signal: does any sufficiently-confident NER entity overlap the
    candidate finding? Returns the best matching span/score or None.
    """
    best = None
    for ent in entities:
        if ent["score"] < NER_SCORE_THRESHOLD:
            continue
        span = _normalize(ent["span"])
        if not span:
            continue
        # Overlap either direction: entity inside finding or finding inside entity.
        if span in finding or finding in span:
            if best is None or ent["score"] > best["score"]:
                best = ent
    return best


def map_to_codes(entities, document_text):
    """
    Finds which billing-dictionary entries are supported by this document.

    Primary signal : word-boundary text match of each dictionary key.
    Secondary signal: NER entity overlap + confidence.
    Guard          : skip findings that appear in a negated context.

    Returns a list of dicts:
        {"finding", "code", "description", "negated", "entity_support_score"}
    """
    found = []
    text_lower = _normalize(document_text)
    for finding, (code, desc) in BILLING_DICTIONARY.items():
        if not _contains_finding(text_lower, finding):
            continue
        if _is_negated(text_lower, finding):
            # Negated mention: don't propose it as positive evidence.
            continue
        support = _entity_support(finding, entities)
        found.append({
            "finding": finding,
            "code": code,
            "description": desc,
            "negated": False,
            "entity_support_score": round(support["score"], 3) if support else None,
        })
    return found


# STEP 4 -- LLM RECONCILIATION + VERIFICATION

def build_reconciliation_prompt(episode, per_doc_findings):
    """
    Builds a prompt that asks the LLM to reconcile evidence across multiple
    clinical documents and determine whether each billed code is supported.
    """
    billed_codes = episode["billed_codes"]
    documents = episode["documents"]

    prompt = """
You are an expert clinical coding auditor.

Your task is to determine whether each billed code is supported by the clinical
documentation after reconciling evidence across ALL available documents.

Do NOT evaluate each document independently. Instead, compare information across
documents and determine whether they collectively support, fail to support, or
contradict the billed code.

For EACH billed code, assign exactly one verdict:

- supported
    The documentation collectively supports the billed code.
- unsupported
    The documentation does not contain sufficient evidence for the billed code.
- documentation_gap
    The documentation suggests the code may be appropriate, but required
    supporting information is missing.
- contradiction
    Different documents contain conflicting evidence regarding the billed code.

Check the verdicts in THIS ORDER and assign the FIRST one that applies:

1. contradiction
   Assign this if one document indicates the procedure WAS performed and
   another document indicates it was NOT performed. (Example signal: one note
   describes a procedure, another says "no surgical procedure was performed.")
2. documentation_gap
   Assign this if the procedure is only referenced/mentioned in a claim but no
   document/proof actually records it being performed.
3. unsupported
   Assign this if the documents describe a different procedure / no basis for
   the billed code at all.
4. supported
   Assign this if the documents consistently support the billed code.

For every billed code:
1. Reconcile evidence across ALL documents.
2. Cite the document(s) supporting your conclusion.
3. Quote the exact text span(s) VERBATIM from those documents. Every quote must
   appear word-for-word in the document text provided below. Do not paraphrase,
   summarize, or invent quotes. If you cannot find a verbatim span, return an
   empty evidence list rather than fabricating one.
4. Provide reasoning for your verdict. The "reasoning" field must NEVER be empty,
   for ANY verdict. This is a payment-audit record that a human reviewer and the
   provider will read, so a verdict with no stated rationale is unacceptable.
   Especially for unsupported / documentation_gap / contradiction verdicts, which
   reduce or deny payment and must be defensible on appeal.
   - For an unsupported or documentation_gap verdict there will be no quote to
     cite, so the reasoning IS the evidence. State explicitly: (a) what was
     billed, (b) what the documents actually describe instead, and (c) why that
     does not support the billed code. Example shape: "Billed code is X
     (procedure A); the documents only describe procedure B; nothing in any
     document references procedure A."
   - For a contradiction verdict, name the two documents and what each one says.

Return ONLY JSON matching the provided schema. No markdown, no extra text.
"""
    for code in billed_codes:
        prompt += f"- {code}\n"

    prompt += "\nClinical Documents:\n\n"
    for i, (doc, findings) in enumerate(zip(documents, per_doc_findings), start=1):
        prompt += f"Document {i}\n"
        prompt += f"Document Type: {doc['doc_type']}\n\n"
        prompt += "Document Text:\n"
        prompt += doc["text"].strip() + "\n\n"
        prompt += "Extracted Findings:\n"
        if findings:
            for f in findings:
                support = (
                    f" (NER confidence {f['entity_support_score']})"
                    if f.get("entity_support_score") is not None else ""
                )
                prompt += (
                    f"- Finding: {f['finding']}{support}\n"
                    f"  Candidate Code: {f['code']}\n"
                    f"  Description: {f['description']}\n"
                )
        else:
            prompt += "- No candidate findings extracted.\n"
        prompt += "\n"

    return prompt


schema = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "billed_code": {"type": "string"},
                    "verdict": {
                        "type": "string",
                        "enum": sorted(ALLOWED_VERDICTS),
                    },
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "doc_type": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                            "required": ["doc_type", "quote"],
                        },
                    },
                    "reasoning": {"type": "string"},
                },
                "required": ["billed_code", "verdict", "evidence", "reasoning"],
            },
        }
    },
    "required": ["results"],
}


def parse_llm_response(raw_text):
    """
    Robustly extracts the JSON object from the model's reply. Local models
    sometimes wrap JSON in ```json fences or add stray prose. 
    Returns the parsed dict, or {"results": [], "error": ...} on failure.
    """
    if not raw_text or not raw_text.strip():
        return {"results": [], "error": "empty model response"}

    cleaned = raw_text.replace("```json", "").replace("```", "").strip()

    # Scan for a balanced object so trailing/leading text can't derail json.loads.
    start = cleaned.find("{")
    if start == -1:
        return {"results": [], "error": "no JSON object found in response"}

    depth, in_str, esc = 0, False, False
    end = -1
    for i in range(start, len(cleaned)):
        c = cleaned[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break

    if end == -1:
        return {"results": [], "error": "unbalanced JSON braces in response"}

    try:
        parsed = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as e:
        return {"results": [], "error": f"JSON parse error: {e}"}

    if not isinstance(parsed, dict) or "results" not in parsed:
        return {"results": [], "error": "JSON missing 'results' key"}
    return parsed


def reconcile(episode, per_doc_findings, model="llama3.2:latest"):

    prompt = build_reconciliation_prompt(episode, per_doc_findings)
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            options={"temperature": 0},   # deterministic for a verification task
        )
    except Exception as e:                  
        return {"results": [], "error": f"Ollama call failed: {e}"}

    return parse_llm_response(response["message"]["content"])


# STEP 4.5 -- POST-CHECKS (grounding + verdict validation)

def verify_quote(quote, documents):
    """
    Confirms a quoted span actually exists in the source documents.
    Exact normalized substring -> grounded/exact. Otherwise a fuzzy match
    (longest contiguous overlap >= threshold of the quote length) -> grounded/fuzzy.
    Returns {"grounded": bool, "match": str, "doc_type": str|None, "ratio": float}.
    """
    q = _normalize(quote)
    if not q:
        return {"grounded": False, "match": "empty", "doc_type": None, "ratio": 0.0}

    best = {"grounded": False, "match": "none", "doc_type": None, "ratio": 0.0}
    for doc in documents:
        d = _normalize(doc["text"])
        if q in d:
            return {"grounded": True, "match": "exact",
                    "doc_type": doc["doc_type"], "ratio": 1.0}
        block = difflib.SequenceMatcher(None, q, d).find_longest_match(0, len(q), 0, len(d))
        ratio = block.size / len(q) if q else 0.0
        if ratio > best["ratio"]:
            best = {
                "grounded": ratio >= QUOTE_GROUNDING_THRESHOLD,
                "match": "fuzzy" if ratio >= QUOTE_GROUNDING_THRESHOLD else "none",
                "doc_type": doc["doc_type"],
                "ratio": round(ratio, 2),
            }
    return best


def validate_and_ground(episode, verdicts):
    """
    Annotates each evidence item with a grounding result, and collect
    episode-level warnings: invalid verdicts, billed codes with no verdict,
    verdicts for codes that were never billed, ungrounded quotes, and
    verdicts with no stated reasoning.
    Returns (annotated_verdicts, warnings).
    """
    warnings = []
    if verdicts.get("error"):
        warnings.append(f"LLM step error: {verdicts['error']}")

    documents = episode["documents"]
    billed = set(episode["billed_codes"])
    seen = set()

    for r in verdicts.get("results", []):
        code = r.get("billed_code")
        seen.add(code)
        if code not in billed:
            warnings.append(f"verdict returned for non-billed code {code!r}")
        if r.get("verdict") not in ALLOWED_VERDICTS:
            warnings.append(f"{code}: invalid verdict {r.get('verdict')!r}")

        # Every verdict must carry a rationale. A blank reasoning is never
        # acceptable on an audit record, and it matters most on the negative
        # verdicts (unsupported / documentation_gap / contradiction), where the
        # reasoning IS the evidence because there is no quote to point at.
        if not (r.get("reasoning") or "").strip():
            warnings.append(f"{code}: verdict '{r.get('verdict')}' has EMPTY reasoning")

        evidence = r.get("evidence", []) or []
        for ev in evidence:
            ev["grounding"] = verify_quote(ev.get("quote", ""), documents)
            if not ev["grounding"]["grounded"]:
                warnings.append(
                    f"{code}: UNGROUNDED quote in evidence -> {ev.get('quote', '')!r}"
                )
        # A 'supported' verdict with zero grounded evidence is a red flag.
        if r.get("verdict") == "supported" and not any(
            ev.get("grounding", {}).get("grounded") for ev in evidence
        ):
            warnings.append(f"{code}: 'supported' verdict has no grounded evidence")

    for code in billed - seen:
        warnings.append(f"billed code {code} received no verdict")

    return verdicts, warnings


# STEP 5 -- EXPLAINABILITY OUTPUT

def print_report(episode, verdicts, warnings):
    print(f"EPISODE {episode['episode_id']}   billed: {', '.join(episode['billed_codes'])}")

    for r in verdicts.get("results", []):
        print(f"\n  Billed code : {r.get('billed_code')}")
        print(f"  Verdict     : {str(r.get('verdict', '?')).upper()}")
        print(f"  Reasoning   : {r.get('reasoning', '')}")
        for ev in r.get("evidence", []) or []:
            g = ev.get("grounding", {})
            tag = "OK" if g.get("grounded") else "UNVERIFIED"
            detail = f"{g.get('match')}, ratio={g.get('ratio')}"
            print(f"    - evidence [{ev.get('doc_type')}] ({tag}: {detail}): \"{ev.get('quote')}\"")

    if warnings:
        print("\n  WARNINGS:")
        for w in warnings:
            print(f"    ! {w}")
    print()


# MAIN

def main():
    sys.stdout = open("output.txt", "w")
    try:
        ner = load_ner()
    except RuntimeError as e:
        print(e)
        return

    for episode in EPISODES:
        try:
            per_doc_findings = []
            for doc in episode["documents"]:
                ents = extract_entities(ner, doc["text"])
                per_doc_findings.append(map_to_codes(ents, doc["text"]))

            verdicts = reconcile(episode, per_doc_findings)
            verdicts, warnings = validate_and_ground(episode, verdicts)
            print_report(episode, verdicts, warnings)
        except Exception as e:                
            print(f"EPISODE {episode.get('episode_id', '?')}: failed with {e}\n")


if __name__ == "__main__":
    main()