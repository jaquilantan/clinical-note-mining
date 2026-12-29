"""ClinicalBERT vectors for a note of any length.

The model reads at most 512 tokens, so a long note is split into overlapping pieces
and the pieces are averaged. Downloads the model (about 440 MB) on first use.
"""
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

NAME = "emilyalsentzer/Bio_ClinicalBERT"
tokenizer = AutoTokenizer.from_pretrained(NAME)
model = AutoModel.from_pretrained(NAME).eval()


def embed(text):
    pieces = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, stride=64,
                       padding=True, return_overflowing_tokens=True)
    pieces.pop("overflow_to_sample_mapping")
    with torch.no_grad():
        out = model(**pieces).last_hidden_state      # pieces x tokens x 768
    return out[:, 0, :].mean(dim=0)                  # one 768-number vector per note


if __name__ == "__main__":
    notes = (Path(__file__).parent / "notes" / "invented_notes.txt").read_text().split("===")
    for i, note in enumerate(notes, 1):
        print(f"note {i}: {tuple(embed(note).shape)}")
