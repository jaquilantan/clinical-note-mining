"""Read clinical notes two ways and compare: a general spaCy model, and an LLM's saved answer.

Runs on the invented notes in notes/. Point NOTES at your own file to use other text.
"""
import csv
import json
import re
from pathlib import Path

import spacy
from gensim.models import Word2Vec

HERE = Path(__file__).parent
NOTES = HERE / "notes" / "invented_notes.txt"
OUT = HERE / "results"

notes = [n.strip() for n in NOTES.read_text().split("===") if n.strip()]
print(f"{len(notes)} notes")

# 1. spaCy: sentences, tokens and named entities
nlp = spacy.load("en_core_web_sm")
rows = []
for i, note in enumerate(notes, 1):
    doc = nlp(note)
    print(f"  note {i}: {len(doc)} tokens, {len(list(doc.sents))} sentences, {len(doc.ents)} entities")
    rows += [(i, e.text, e.label_, spacy.explain(e.label_)) for e in doc.ents]
with open(OUT / "spacy_entities.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["note", "text", "label", "meaning"])
    w.writerows(rows)

# 2. The LLM's answer for note 1. Every phrase must really be in the note.
found = json.loads((HERE / "llm" / "note1_output.json").read_text())
invented = [e["text"] for e in found if e["text"].lower() not in notes[0].lower()]
print(f"\nLLM found {len(found)} entities in note 1; {len(invented)} are not in the note")
for status in ("present", "denied", "family history", "stopped"):
    print(f"  {status}: {', '.join(e['text'] for e in found if e['status'] == status)}")

# 3. Word2Vec, with the settings from the original project
tokens = [re.findall(r"[a-z0-9]+", n.lower()) for n in notes]
model = Word2Vec(tokens, vector_size=100, window=5, min_count=1, workers=1, seed=42)
print(f"\nWord2Vec: {len(model.wv)} words, {model.vector_size} numbers each")
print("Four short notes are far too few to learn meaning. Use hundreds before reading anything into the vectors.")
