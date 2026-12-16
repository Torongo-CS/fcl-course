# Federated continual learning for medical imaging

A self-paced slide course that goes from deep-learning basics to research-level federated continual learning (FCL).

It has 15 sections:

- deep learning foundations;
- CNNs, ResNet, U-Net and ViT, with live simulations;
- federated learning algorithms and the types of FL;
- personalized FL;
- security and privacy;
- backbones and datasets;
- continual learning and its methods (EWC, LwF, replay, DER and more);
- FCL algorithms and when to use which;
- knowledge distillation, weak supervision and reinforcement learning;
- a coding lab and research skills.

Each section ends with about 20 quiz questions that get harder as you go, plus flashcards. Code is explained one numbered step at a time.

## Open it

- **Online:** the GitHub Pages link in this repository's About box.
- **Offline:** download `index.html` and open it in any browser. Everything is inside that one file, so it needs no internet and is not affected by ad blockers.

Use the Next/Back buttons or the arrow keys. The course remembers where you stopped in each section.

## Edit it

| File | What it holds |
| --- | --- |
| `js/s00-start.js` to `js/s14-research.js` | The content of each section: slides, quiz and flashcards |
| `js/sims.js` | The interactive simulations |
| `js/app.js` | The slide engine |
| `dev.html` | The page shell and all styles |
| `vendor/` | KaTeX, highlight.js and the fonts, with their licences |

Steps:

1. Edit the files.
2. For a quick preview, serve the folder (`python -m http.server`) and open `dev.html`. The preview loads KaTeX and fonts from the web.
3. Run `python build.py` to regenerate the single-file `index.html`.
4. Commit both your changes and the new `index.html`.

### Writing code in steps

Inside a `<py>…</py>` block, a line like this starts a new numbered step:

```python
#@ Step title :: Plain-English explanation of the lines below.
```

Blocks without such lines are shown as one plain code box.

## Credits

- Maths: [KaTeX](https://katex.org) (MIT licence).
- Code colouring: [highlight.js](https://highlightjs.org) (BSD-3 licence).
- Fonts: Atkinson Hyperlegible, Source Serif 4 and JetBrains Mono (SIL Open Font Licence).
