import torch

from clean import clean
from model import GPT
from tokenizer import CharTokenizer


def test_tokenizer_round_trip():
    tok = CharTokenizer.from_text("hello world")
    assert tok.decode(tok.encode("hello")) == "hello"


def test_clean_removes_license():
    raw = ("License\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n\n"
           "CHAPTER I.\n\nA line that\nbreaks in the middle.\n\n"
           "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nMore license")
    assert clean(raw) == "A line that breaks in the middle.\n"


def test_model_cannot_see_the_future():
    torch.manual_seed(0)
    model = GPT(vocab_size=10, block_size=8, n_embd=16, n_head=2, n_layer=2).eval()
    a = torch.randint(10, (1, 8))
    b = a.clone()
    b[0, 5:] = (b[0, 5:] + 1) % 10          # change only the later characters
    out_a, out_b = model(a)[0], model(b)[0]
    assert out_a.shape == (1, 8, 10)
    assert torch.allclose(out_a[:, :5], out_b[:, :5])
