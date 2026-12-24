# Tiny GPT

A small character-level, decoder-only Transformer written in PyTorch, trained on books by Jane Austen.
It continues text in that style. 

## Results

| Model | Parameters | Validation loss |
| --- | --- | --- |
| Bigram baseline | 6,400 | 2.397 |
| Tiny GPT | 820,560 | 1.343 |

![Loss curve](runs/gpt/loss.png)

Sample (prompt "It is a truth", temperature 0.8):

> It is a truth a summer angance of her friend, the pianoforte.
>
> "Very true beautiful two woman on character in her increasing to by the time before her most put herself many than we can any much apprehension on her necline, she had she had received to by her heart sisters.

## Run it

    pip install -r requirements.txt
    python generate.py "It is a truth"
    uvicorn app:app            # API, try http://127.0.0.1:8000/docs
    python ui.py               # web page


## Data

Five novels by Jane Austen, downloaded as plain-text UTF-8 from Project Gutenberg in December 2026.

| Book | Source | Used for |
| --- | --- | --- |
| Pride and Prejudice | https://www.gutenberg.org/ebooks/1342 | Training |
| Emma | https://www.gutenberg.org/ebooks/158 | Training |
| Sense and Sensibility | https://www.gutenberg.org/ebooks/161 | Training |
| Northanger Abbey | https://www.gutenberg.org/ebooks/121 | Training |
| Persuasion | https://www.gutenberg.org/ebooks/105 | Validation only |

The book files are not included in this repository.

    python clean.py
    python train.py --steps 5000

## Data checks

- Training text: 2,666,255 characters from four novels, with 80 distinct characters.
- Rare symbols (é, à, ï, œ, £, &, digits) appear normally in the text, so they were kept.
- Leakage check: none of 710 validation paragraphs (over 200 characters each) appears in the training text.
- Duplicate check: all five source files have different MD5 checksums.

## Experiments




