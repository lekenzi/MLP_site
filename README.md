# Machine Learning Practice, animated

scikit-learn from raw table to tested model, explained with moving pictures, plain words, worked numbers and code that runs.

**Site:** https://lekenzi.github.io/MLP_site/

Unofficial study material based on the lecture slides of Machine Learning Practice by Dr. Ashish Tendulkar (IIT Madras BS degree). Not affiliated with the course. Mistakes found in the slides and all other sources are listed on the site under "Sources and corrections".

```bash
npm install
npm run dev      # http://localhost:4321/MLP_site/
npm test         # the maths, every animation at every step and extreme input, the practice questions
npm run build
```

- `src/content/chapters` chapters, with `cards`, `quiz` and `exam` beside them
- `src/content/more` the parts "Going deeper", "Where it is used" and "Worked problems" (not from the slides, with sources)
- `src/viz/packs` animations: each is a function of its inputs, the scene and the time
- `src/lib` the maths and the small learning algorithms the animations run
- `scripts/check_links.py` checks internal links, `scripts/check_code.py` runs every code example (needs scikit-learn and pandas)
