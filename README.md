## Tiny GPT

A small character-level, decoder-only Transformer written in PyTorch, trained on books by Jane Austen.
It continues text in that style. 

![Tiny GPT UI](docs/examples/image.png)

### Results

| Model | Parameters | Validation loss |
| --- | --- | --- |
| Bigram baseline | 6,400 | 2.397 |
| Tiny GPT | 820,560 | 1.343 |

![Loss curve](runs/gpt/loss.png)

Sample (prompt "It is a truth", temperature 0.8):

> It is a truth a summer angance of her friend, the pianoforte.
>
> "Very true beautiful two woman on character in her increasing to by the time before her most put herself many than we can any much apprehension on her necline, she had she had received to by her heart sisters.

### Run it

    pip install -r requirements.txt
    python generate.py "It is a truth"
    uvicorn app:app            # API, try http://127.0.0.1:8000/docs
    python ui.py               # web page


### Data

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

### Data checks

- Training text: 2,666,255 characters from four novels, with 80 distinct characters.
- Rare symbols (é, à, ï, œ, £, &, digits) appear normally in the text, so they were kept.
- Leakage check: none of 710 validation paragraphs (over 200 characters each) appears in the training text.
- Duplicate check: all five source files have different MD5 checksums.

### Experiments

#### Clean vs raw data

Same model, settings, vocabulary (104 characters) and validation text (cleaned Persuasion). 5,000 steps each.

| Training text | Train loss | Validation loss |
| --- | --- | --- |
| Raw | 1.234 | 1.467 |
| Cleaned | 1.178 | 1.332 |

Why I ran this: to measure how much data cleaning affects validation loss when the model and settings stay the same.

Cleaned data gave a validation loss 0.135 lower. Part of this is likely because the validation text is cleaned too, so the raw model faced unfamiliar line breaks and punctuation. This is one run of each.

#### Removing the causal mask

| Model | Train loss | Validation loss |
| --- | --- | --- |
| With mask | 1.175 | 1.343 |
| Without mask | 0.029 | 0.030 |

Without the mask, the model can see the character it is asked to predict, so the loss is misleadingly low. When generating, that character does not exist yet, and the output degrades:

> It is a truthtttttUttttttttttttttttttttttttttttttttttttttttttttt th gonveclintline fant entition

Lesson: low validation loss means little if information leaks from the answer.

### Model

| Setting | Value |
| --- | --- |
| Layers / heads | 4 / 4 |
| Embedding size | 128 |
| Context length | 64 characters |
| Vocabulary | 80 characters |
| Parameters | 820,560 |
| Training | 5,000 steps, batch size 32, AdamW, learning rate 0.001 |

The weights are saved in `runs/gpt/model.pt` and the settings and vocabulary in `runs/gpt/config.json`. Package versions are pinned in `requirements.txt`.

<details>
<summary>More example prompts</summary>

![It is a truth](docs/examples/prompt1.png)
![Elizabeth looked at him and](docs/examples/prompt2.png)
![Mr. Darcy was](docs/examples/prompt3.png)
![My dear Emma](docs/examples/prompt4.png)
![The next morning, Catherine](docs/examples/prompt5.png)
![I cannot believe that](docs/examples/prompt6.png)
![Dear Sir](docs/examples/prompt7.png)

</details>

All examples use temperature 0.8 and length 300.

<details>
<summary>Effect of temperature</summary>

Same prompt ("It is a truth"), length 300.

**0.3: safer and repetitive**

![Temperature 0.3](docs/examples/temp03.png)

**800: length increase**

![Temperature 0.8](docs/examples/temp80.png)

**1.2: more varied, more mistakes**

![Temperature 1.2](docs/examples/temp12.png)

</details>

### Run with Docker

Build the image and start the API:

```bash
docker build -t tiny-gpt .
docker run --rm -p 8000:8000 tiny-gpt
```

Then open http://127.0.0.1:8000/docs to try it in the browser, or call it from a second terminal:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" -d '{"prompt":"It is a truth"}'
```

On WSL, if `curl` cannot connect, use `curl.exe` instead.

Press Ctrl+C to stop the container.