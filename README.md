# Loose Threads: a clothing review analyzer

A clothing shop gets hundreds of reviews and cannot read them all. This service reads them and answers
two questions: which customers are unhappy, and what are they unhappy about (fit and size, fabric and
quality, colour and print, price, comfort, look and style). It works on one review or on a CSV file.

- **What it does:** labels each review negative, mixed or positive, names the topics, marks the words that decided it, and
  puts the most urgent reviews first.
- **Who it helps:** an online shop that wants to answer unhappy customers first and see what to fix.
- **Built with:** Python, FastAPI, scikit-learn, plain HTML and JavaScript, Docker, Railway.

The model is small and trained in this repository. It needs no API key, no GPU and no paid service.

**Live demo:** https://loose-threads-production-d601482b.up.railway.app

The server goes to sleep when nobody is using it, and the first visit wakes it up. If the page does not
open at once, wait a little and refresh it. Please allow up to 5 minutes.

![Result for one review: the words that pushed the prediction are underlined](docs/screenshot-one-review.png)

![Dashboard for a file of 100 reviews](docs/screenshot-file.png)

## Quick start

Python 3.12 is needed.

```bash
git clone https://github.com/nurlanbagishli10/task-5-end-to-end-ai.git
cd task-5-end-to-end-ai
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app
```

Open http://127.0.0.1:8000. In "A file of reviews", press "Use the sample file" to see the dashboard: it
holds 100 reviews drawn at random from the test set.

With Docker:

```bash
docker build -t loose-threads .
docker run --rm -p 8000:8000 loose-threads
```

Putting it online (Railway, Render, Hugging Face Spaces): [docs/DEPLOY.md](docs/DEPLOY.md).

## Results

Measured on 4,527 reviews of 230 products that the model never saw in training.

| Term | Meaning |
|---|---|
| Accuracy | share of reviews labelled correctly |
| Precision | of the reviews the model called negative, the share that really are |
| Recall | of the reviews that really are negative, the share the model found |
| F1, macro-F1 | F1 combines precision and recall; macro-F1 is its average over the three classes, so rare ones count too |
| PR-AUC | how well the model puts negative reviews at the top of a list; 1 is perfect |

| | This model | Always answering "positive" |
|---|---|---|
| Accuracy | 0.830 | 0.770 |
| Macro-F1 (all three classes count equally) | **0.660** (95% interval 0.640 to 0.677) | 0.290 |
| PR-AUC for finding negative reviews | **0.634** | 0.105 |

Accuracy alone misleads here. 77% of the reviews are positive, so a program that never finds a single
unhappy customer still scores 0.770. Macro-F1 and PR-AUC show the difference.

| Class | Precision | Recall | Test reviews |
|---|---|---|---|
| negative (1-2 stars) | 0.623 | 0.506 | 474 |
| mixed (3 stars) | 0.426 | 0.582 | 565 |
| positive (4-5 stars) | 0.947 | 0.914 | 3,488 |

- Of the 474 negative reviews, 240 are labelled negative, 192 mixed and 42 positive. So 91% are at
  least noticed, but the line between "negative" and "mixed" is blurry.
- Of the 100 reviews ranked most urgent, 73 have 1-2 stars and 94 have 1-3 stars.
- The probability of "negative" is too cautious in the upper half: reviews given about 45% were really
  negative 62% of the time (expected calibration error 0.033). The order is right, the number is low.

![Confusion matrix](reports/confusion_matrix.png)

![Precision and recall for negative reviews, and calibration](reports/negative_reviews.png)

### Beyond the random test set

**Challenge set** ([data/challenge_set.csv](data/challenge_set.csv), 42 short texts, written
before the model was run on them): 25 correct.

| Category | Correct | What happens |
|---|---|---|
| Plain statements | 5 of 5 | |
| Very short ("Meh") | 5 of 5 | |
| Two opinions in one sentence | 4 of 5 | |
| Negation | 4 of 6 | "The fabric does not feel cheap" is read as negative |
| Typos | 3 of 4 | The fourth has too many unknown words and is reported as unclear |
| Sarcasm | 2 of 5 | "I just adore paying full price for a dress with a broken zipper" is read as positive |
| Softened praise | 1 of 5 | "Not bad" is read as negative |
| Delivery and service | 1 of 3 | The model only learned about the clothes themselves |
| Not English | 0 of 4 | All four are reported as "unclear", which is the intended behaviour |

**Departments it was not trained on.** The model was retrained five times, each time without one
department, and tested on that department. Macro-F1 without it / with it: Tops 0.631 / 0.666, Dresses
0.644 / 0.662, Bottoms 0.650 / 0.645, Intimate 0.669 / 0.673, Jackets 0.615 / 0.567 (only 85 reviews, so
that last pair is mostly noise). It travels well between kinds of clothing. Products other than clothing
were not tested.

**Aspects.** Checked on 120 sentences from the test reviews, labelled one by one for this
project. The sample is small, and the labels and the keyword list come from the same source, which can bias the
result, so read these as rough figures. The test sentences were labelled first; the keyword list was then adjusted only on training reviews.

| Sentences | Aspect found: precision / recall | Complaint found: precision / recall |
|---|---|---|
| 60 from any review | 0.82 / 0.87 | 0.60 / 0.50 (only 12 complaints) |
| 60 from 1-3 star reviews | 0.82 / 0.91 | 0.84 / 0.71 (38 complaints) |

Finding the topic works better than judging the opinion about it. On a sample of 1,000 five-star training
reviews, 27% still get at least one "complaint"; some are real ("runs large, size down"), some are false.
Use the aspect ranking to decide where to look, not as an exact count.

### Speed and memory

One review takes 4.0 ms (median) and 5.2 ms (95th percentile) over HTTP, and a batch of 1,000 reviews
0.41 s. The server uses 166 MB of memory when idle and 175 MB at its peak in this benchmark. These numbers
come from a shared 4-core machine; in runs where other programs kept it busy, the same requests took 44 to 60 ms
and 4 s. In Docker with half a CPU and a 512 MB limit, the server started in 2.8 s and used 206 MB after
three simultaneous uploads of 5,000 rows.

## API

Interactive reference at `/docs` (that page loads its viewer from a CDN; everything else is self-contained).

| Request | Answer |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /api/model` | Version, test metrics, limitations, size limits |
| `POST /api/analyze` | Sentiment, aspects and word weights for one review |
| `POST /api/analyze/batch` | Summary and one result per review, up to 1,000 |
| `POST /api/analyze/csv` | The same for an uploaded CSV, up to 5,000 rows and 5 MB |
| `POST /api/analyze/csv?format=csv` | The uploaded table with result columns added |

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Lovely colour, but it runs small."}'

curl -X POST http://127.0.0.1:8000/api/analyze/csv -F "file=@app/static/sample-reviews.csv"

curl -X POST "http://127.0.0.1:8000/api/analyze/csv?format=csv" \
  -F "file=@app/static/sample-reviews.csv" -F "text_column=Review Text" -o result.csv
```

Mistakes get a clear answer: 422 for invalid input, 400 for an unusable CSV, 413 for something too large.
The CSV reader accepts commas, semicolons, tabs and pipes, UTF-8, UTF-16 and Windows-1252, and files without
a header. It finds the review column by name or by content. In the exported file, cells that a spreadsheet
would run as a formula are turned into plain text.

Reviews are processed in memory. They are not stored, and the server log holds only the request paths.

## How it works

1. **Labels.** 1-2 stars are negative, 3 mixed, 4-5 positive. Three classes rather than two, because 3-star
   reviews usually praise one thing and complain about another, and forcing them to either side would
   hide that.
2. **Split.** Reviews without text and repeated texts are removed (22,634 of 23,486 remain). All reviews of
   one product go to the same side, so the test measures products the model has not read about.
3. **Model.** TF-IDF over single words and word pairs, then logistic regression. Titles are added as extra
   short training examples. Word pairs let it learn "not flattering", which single words cannot express.
4. **Decision.** Probabilities are multiplied by fixed weights (negative 3.25, mixed 3.5, positive 1) before
   the largest wins. Without this, a model trained on 77% positive reviews rarely answers "mixed". The
   weights were chosen on training data, and the probabilities shown to the user stay unweighted.
5. **Explanation.** A linear model's score is a sum over words, so each word's share can be shown exactly.
   A test checks that the shares add up to the score.
6. **Aspects.** The review is cut into clauses at punctuation and words like "but". A keyword list names the
   aspects in each clause, and the same model judges the clause. Phrases that name a defect ("too small",
   "see-through") always count as a complaint. All rules are in [analyzer/aspects.py](analyzer/aspects.py).
7. **Unclear.** If the model knows fewer than half of the words, it says so instead of guessing "positive".

### Model choice

Five-fold cross-validation on the training reviews, grouped by product. Titles stand in for clauses, since
they are the only short texts with a rating, so the score is the average of both columns.

| Candidate | Features | F1, reviews | F1, titles | Score |
|---|---|---|---|---|
| Majority baseline | - | 0.290 | 0.290 | 0.290 |
| Complement naive Bayes, words 1-2 | 41,384 | 0.626 | 0.598 | 0.612 |
| Linear SVM, words 1-2 | 41,384 | 0.629 | 0.616 | 0.623 |
| Logistic, single words | 5,349 | 0.623 | 0.617 | 0.620 |
| Logistic, words 1-2, without titles | 40,088 | 0.637 | 0.589 | 0.613 |
| **Logistic, words 1-2** | 41,384 | 0.640 | 0.621 | **0.631** |
| Logistic, words 1-3 | 87,038 | 0.641 | 0.619 | 0.630 |
| Logistic, words 1-2 and characters 3-5 | 67,192 | 0.639 | 0.625 | 0.632 |

The best score belongs to the last row, but the difference is smaller than one standard error (0.005). The
rule is to take the candidate with the fewest features among those within one standard error. Two other
strengths of regularisation were tried as well; all numbers are in
[reports/cross_validation.json](reports/cross_validation.json).

## Model card

- **Intended use:** sorting English clothing reviews so that people read the unhappy ones first, and seeing
  which topics come up in complaints.
- **Not for:** automatic replies or refunds, judging staff or individual customers, other languages, or
  products other than clothing.
- **Training data:** 18,107 reviews of women's clothing from one online shop, with names already removed by
  the publisher. Labels come from star ratings, and customers use stars differently, so some labels are wrong.
- **Bias:** the reviewers are customers of one shop for women's clothing. The model learned their
  vocabulary, sizes and taste. Men's or children's clothing, other price levels and non-native English were
  not tested and may work worse.
- **Known failures:** sarcasm, "not bad" and similar phrases, delivery and service complaints, aspects in
  unusual wording.

## Reproduce the numbers

```bash
pip install -r requirements-dev.txt
python -m pytest                     # tests
python -m training.train             # cross-validation, then writes artifacts/ (5 to 20 minutes)
python -m training.evaluate          # writes reports/ and the figures
python -m training.aspect_scoring    # compares complaint thresholds
python -m training.benchmark         # speed and memory (Linux)
```

Seeds are fixed: training twice on the same machine gave an identical model file. The file stores the scikit-learn
version it was made with, and the server refuses to start with a different one.

## Structure

```
analyzer/    text splitting, model wrapper, aspect rules, batch summary
app/         FastAPI service, CSV reading and writing, the page in static/
training/    data split, model comparison, evaluation, benchmark
artifacts/   the trained model (1.5 MB) and its description
data/        the reviews, the challenge set, the labelled sentences
reports/     every number and figure quoted above
tests/       pytest suite
```

## Limits of the service

There is no login and no rate limit, so put one in front before using it with real customers. A large file
is processed while the request waits; for more than 5,000 rows a job queue would be the next step.

## Data and licence

Reviews: "Women's E-Commerce Clothing Reviews" by nicapotato on
[Kaggle](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews), CC0 public domain,
copied from the GitHub repository
[AFAgarap/ecommerce-reviews-analysis](https://github.com/AFAgarap/ecommerce-reviews-analysis).
The code is under the MIT licence, see [LICENSE](LICENSE).
