# Clinical Natural Language Technology for Health Care

Intern assessment submission for **Cotiviti**.

This project explores Clinical Natural Language Technology in context of the use of NLP and
large language models to extract, structure, and reason over unstructured
healthcare text and demonstrates an applied proof of concept for
**cross-document payment-integrity verification**.



## Contents

| File | Description |
|------|-------------|
| `Cotiviti Assessment Report.docx` | Two-page written report: concept, trends, opportunities & threats, and strategic recommendations for Cotiviti, with bibliography. |
| `Cotiviti Assessment Report.pdf` | Report in pdf format.|
| `improved_poc.py` | Proof-of-concept script (see below). |
| `Cotiviti Presentation Deck.pptx` | Slide deck summarizing the report and the proof of concept. |
| `Cotiviti Presentation Deck.pdf` | Slide deck in pdf format.|
| `Cotivit Assessment Presentation.mp4` | Recorded video walkthrough of the presentation and a live demo of the POC. |



## Proof of Concept

**Concept:** Given several documents from a single patient's care episode plus
the billed code(s), the system extracts clinical evidence from each document,
maps findings to billing codes, and uses a language model to **reconcile that
evidence across documents** determining whether each billed code is
*supported*, *unsupported*, has a *documentation gap*, or is *contradicted*.
Every verdict is traceable to the specific source text that justifies it.

### Pipeline

1. **Input** — a synthetic patient episode (multiple documents) and billed codes.
2. **Clinical NER** — a biomedical NER model extracts clinical entities from each document.
3. **Code mapping** — extracted findings are mapped to billing codes via a synthetic dictionary.
4. **LLM reconciliation** — a local language model compares evidence across documents and assigns a verdict with reasoning.
5. **LLM validation** - each evidence is checked and validated in the source using exact/fuzzy match techniques to minimize the occurance of any hallucinated outputs.
5. **Explainable output** — each verdict is returned with its supporting evidence and reasoning.

### Design notes

- **Hybrid by design.** A fast NER pass provides deterministic evidence; the LLM does the
  heavier cross-document reasoning. This mirrors the direction of the field
  toward hybrid architectures.
- **Explainability first.** Every verdict is linked to its source text,
  reflecting the report's human-in-the-loop recommendation.
- **Synthetic data only.** All clinical notes are fictional. No real patient
  data is used.
- **Proof of concept, not production.** A production system would use a
  clinically pretrained extraction model (e.g. BioBERT / ClinicalBERT), a larger
  reasoning model, and real-document preprocessing (OCR, document
  classification, record linkage).

### Models used

- **NER:** [`d4data/biomedical-ner-all`](https://huggingface.co/d4data/biomedical-ner-all)
  — a DistilBERT-based biomedical NER model (inference only).
- **LLM:** a local model served via [Ollama](https://ollama.com)
  (`llama3.2`).

## Running the POC

### Requirements

- Python 3.10+
- [Ollama](https://ollama.com) installed and running
- Python packages:

```bash
pip install transformers torch ollama
```

### Pull the language model

```bash
ollama pull llama3.2
```

### Run

```bash
python poc.py
```

The script processes each synthetic episode and prints a verdict, the supporting
evidence, and the model's reasoning for each billed code. *(On first run, the NER
model downloads automatically.)*

---

## Notes

This repository was created as part of an intern assessment. The proof of concept
is intentionally minimal and its purpose is to demonstrate the core concept end to
end, not to serve as a deployable system.
