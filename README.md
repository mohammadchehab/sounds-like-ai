# sounds-like-ai

Paste a text and it tells you how much it sounds like AI wrote it. It runs on your own machine and the text never leaves it, so you don't need an account or a key, and there's no word limit per month.

I wanted to know if my own posts sound like AI, and I didn't want to rely on a website for that, so I asked Claude to build this one.

## Run it

You need Python 3.10 or newer.

```
git clone https://github.com/mohammadchehab/sounds-like-ai
cd sounds-like-ai
python3 -m venv v
v/bin/pip install -r requirements.txt
v/bin/python sounds_like_ai.py --web
```

Open http://127.0.0.1:8765 and paste your text. If it's a long one you get a score for each part too, so you can see which part to write again.

From a terminal or a script:

```
v/bin/python sounds_like_ai.py post.txt
v/bin/python sounds_like_ai.py --json post.txt
```

50% is the line, and it exits with 1 when a text sounds like AI. A text needs 40 words, and it only knows English.

## How often it's wrong

We tested it on 28 December 2026, on texts it was not trained on.

| Texts | AI texts caught | Human texts wrongly flagged |
|---|---|---|
| [2026 AI detector benchmark](https://github.com/mattc95/2026-AI-DETECTOR-BENCHMARK), a fifth kept out of training | 102 of 108 | 1 of 107 |
| [News articles](https://github.com/jenna-russell/human_detectors), a source it never trained on | 145 of 150 | 11 of 150 |
| [Claude and Gemini texts from December 2026](https://github.com/lukitukixx/ai-text-detection), never trained on | 194 of 240 | |
| Essays by people who learned English as a second language, never trained on | | 3 of 146 |
| Texts written with AI that was told to sound plain, never trained on | 20 of 128 | |

The last row is where it's weak. If somebody tells the AI to write plainly, most of it gets through. It also flags some texts that a person wrote, most often polished news writing. So a score is a hint, not proof. Don't use it to accuse a student or a colleague.

## Where the model comes from

It's a small language model, [DistilRoBERTa](https://github.com/huggingface/transformers), which we changed by training it further on about 9,700 passages by people and by AI. The texts themselves are not in this repository. They come from [Ghostbuster](https://github.com/vivek3141/ghostbuster-data), the benchmark above, [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT), the openly licensed parts of [GUM](https://github.com/UniversalDependencies/UD_English-GUM), README files of npm packages from before June 2022, and about 120 texts that Claude wrote for this.

DistilRoBERTa is under the Apache 2.0 licence, and a copy is in `model/`. MIT licence for the code.

I had it made to check what I write about [Brewser](https://github.com/mohammadchehab/brewser-releases), a browser for AI agents that you can host yourself for free.
