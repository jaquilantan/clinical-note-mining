# The standard tool thought acetaminophen was a place

Pulling symptoms, diseases and medicines out of hospital notes, and keeping "denies fever" from turning into a fever.

![Three pages of the marked-up note](report/preview.png)

**[See the marked-up note (PDF)](report/Clinical_Note_Markup.pdf)**

## What's here

| File | What it does |
|---|---|
| `notes/invented_notes.txt` | Four invented discharge notes |
| `pipeline.py` | Reads them with spaCy, checks the LLM's answer against the note, and trains Word2Vec |
| `llm/` | The prompt, and Claude's saved answer for note 1 |
| `clinicalbert.py` | ClinicalBERT vectors for notes longer than 512 tokens |
| `results/` | What spaCy found |

## What the example shows

- spaCy's general model labels **acetaminophen a place** and **sumatriptan a nationality**. It misses every symptom.
- The LLM finds 13 terms in note 1, and all 13 are really in the note.
- **Five of the 13 aren't true of the patient now**: three are ruled out, one is her mother's, and one is a stopped medicine.

## Run it

```bash
pip install spacy gensim
python -m spacy download en_core_web_sm
python pipeline.py
```

`clinicalbert.py` also needs `torch` and `transformers`, and downloads the model the first time. I haven't tested this version of that script.

## About the data

I first built this on MIMIC-III discharge notes for headache patients. The data use agreement doesn't allow note text to be shared, so every note here is invented. Don't paste real patient notes into an AI service unless your data agreement allows it.

## Limits

One note shows the idea, not the accuracy. The next step is to label a set of notes by hand and score both methods.

## Credits

I built the original pipeline with spaCy, Word2Vec, ClinicalBERT and an LLM. I used Claude to write the invented notes, answer the example prompt, rework the scripts, design the PDF and draft this page. Code is under the MIT License.
