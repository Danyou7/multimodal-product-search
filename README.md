# Multimodal Product Search (CLIP)

Search a fashion catalogue by **text** ("red checked shirt for men", "kemeja putih pria") or by **photo**. Images
and text are embedded into one vector space with CLIP, and FAISS returns the nearest products. The focus of the
project is a **measured retrieval evaluation**: 100 text queries in English and Indonesian, 500 image queries,
5 methods, and paired bootstrap confidence intervals for every comparison.

**Live demo:** https://multimodal-item-search-bydanutirta.streamlit.app/

![Example searches](eval/figures/example_searches.png)

*Top 5 results of `clip_b32` for three text queries and one image query, with cosine similarity, type and colour.
The Indonesian query is translated to English first.*

## Research questions and answers

All numbers below are nDCG@10 on the 1,455 test products of a 10k sample (see [Evaluation](#evaluation)).
Brackets are 95% paired-bootstrap confidence intervals of the difference.

| # | Question | Answer |
|---|---|---|
| RQ1 | How much does semantic search (CLIP) beat keyword search (TF-IDF over product names)? | **+0.18** [+0.12, +0.25] overall (0.45 vs 0.26). The margin is largest on queries that do not repeat the product name: usage/style queries (0.34 vs 0.06) and free descriptions (0.29 vs 0.04). |
| RQ2 | Accuracy vs speed of a small vs large CLIP? | ViT-L/14 is **not reliably better** for text → image (+0.035 [−0.003, +0.072]) but needs ~1.7× the query time on CPU (84 vs 49 ms). For image → image it gains +0.037 [+0.021, +0.052] under loose relevance, at ~12× the image-encoding cost (824 vs 66 ms). |
| RQ3 | How bad is CLIP on Indonesian queries, and what fixes it best? | Plain CLIP drops from 0.62 (English) to **0.27** on the Indonesian twin of the same query. **Translating to English first** brings it to 0.57 (+0.30 [+0.21, +0.40]). It beats the multilingual text encoder `mclip` (0.35) by +0.23 [+0.14, +0.32]. |
| RQ4 | Gain from fine-tuning CLIP on product data? | Not done (optional stage). |
| RQ5 | Which queries fail most often? | Out-of-vocabulary **Indonesian words** cause 24 of 39 `clip_b32` failures. After translation, most remaining failures are **indirect queries**: functional ("something to keep my trousers from falling down"), a distractor noun ("something to wear under a *shirt*" returns shirts), or abstract usage ("winter clothes"). Text queries rarely fail on colour. Image → image fails mostly on **neighbouring shades** (black/grey, blue/navy). |

## Main results

Text → image, 100 queries (50 English + 50 Indonesian twins with the same meaning):

| Method | nDCG@10 all | English | Indonesian | Recall@10 | Query latency (median, CPU) |
|---|---|---|---|---|---|
| `tfidf`: keyword search over product names | 0.264 | 0.467 | 0.062 | 0.43 | 0.4 ms |
| `clip_b32`: CLIP ViT-B/32, zero-shot | 0.446 | 0.621 | 0.272 | 0.80 | 49 ms |
| `clip_large`: CLIP ViT-L/14, zero-shot | 0.481 | **0.661** | 0.301 | 0.82 | 84 ms |
| `clip_b32_translate`: Indonesian → English, then `clip_b32` | **0.597** | 0.621 | **0.573** | **0.90** | 83 ms |
| `mclip`: multilingual text encoder + `clip_b32` images | 0.465 | 0.585 | 0.346 | 0.83 | 24 ms |

![Accuracy vs latency](eval/figures/accuracy_vs_latency.png)

**Image → image**, 500 test products as queries (each query is excluded from its own results). Relevance is
*strict* (same type and colour) or *loose* (same type).

| Method | nDCG@10 strict | nDCG@10 loose | Image encoding (median, CPU) |
|---|---|---|---|
| `clip_b32` | 0.29 | 0.72 | 66 ms |
| `clip_large` | 0.29 | 0.76 | 824 ms |

More tables and charts are in the notebooks:
- [`02_results_analysis.ipynb`](notebooks/02_results_analysis.ipynb): CIs, the language gap and a per-query-type heatmap.
- [`03_error_analysis.ipynb`](notebooks/03_error_analysis.ipynb): failure galleries, translation errors and cause categories.

## How it works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (offline, once)"]
        A[Product photos] --> B[CLIP image encoder]
        B --> C[L2-normalised embeddings<br/>cached as .npy]
        C --> D[(FAISS IndexFlatIP)]
    end
    subgraph Query["Query (online)"]
        Q1[Text query] --> L{Indonesian?}
        L -- yes --> T[opus-mt-id-en<br/>translation] --> E[CLIP text encoder]
        L -- no --> E
        Q2[Photo] --> F[CLIP image encoder]
        E --> S[Search top-k]
        F --> S
    end
    D --> S --> R[Products ranked by<br/>cosine similarity]
```

Because the vectors are L2-normalised, inner product equals cosine similarity, so `IndexFlatIP` is an exact
nearest-neighbour search. A text query and a product photo can be compared directly because CLIP was trained to place
an image and its caption close together.

## Evaluation

- **Data:** [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
  by Param Aggarwal, MIT licence. Cleaning:
  - 44,446 rows in `styles.csv`; 5 dropped because the image is missing, leaving 44,441.
  - Split 70/15/15 by product, stratified by `articleType`.
  - Experiments use a fixed stratified 10k sample (seed 42). Its test split has 1,455 products, and that split is the
    search index for evaluation.
- **Text queries** ([`eval/text_queries.jsonl`](eval/text_queries.jsonl)):
  - 100 queries in 50 English/Indonesian pairs.
  - Six types: category, category + colour, category + gender, category + colour + gender, usage, and free description.
  - Relevance comes from metadata: each query has a rule such as `{"articleType": "Shirts", "baseColour": "White"}`.
  - Every query has at least 5 relevant products in the index, checked by `python -m src.validate_queries`.
- **Image queries:** 500 random test products; strict and loose relevance as above.
- **Metrics:** Recall@1/5/10, Precision@5/10, mAP@10 and nDCG@10, plus latency (encode + search, median and p95).
- **Comparisons:** paired bootstrap over queries (1,000 resamples), reporting the difference with a 95% CI.
  A method is only called better when the CI excludes 0.
- **Reproducibility:**
  - Fixed seeds, and embeddings cached per (model, data).
  - Every run stores its config, model versions, git commit and metrics in `eval/results/<run_id>/`.
  - Final run: `20261202-172719`.

## Limitations

- **Relevance comes from metadata.** A product that truly matches can count as a miss if its label is wrong or the
  rule is too narrow (7 of 57 analysed failures). Colour labels in particular overlap (Silver / Steel / White).
- **Small query set.** 100 text queries; per-type groups have only 12–22 queries, so per-type numbers are noisy.
- **AI-assisted labelling.** Most text queries and the error-cause labels in
  [`eval/error_categories.csv`](eval/error_categories.csv) were written with AI assistance (Claude). The queries could
  therefore share the model-like phrasing that CLIP handles well.
- **Oracle language detection.** `clip_b32_translate` translates only queries labelled Indonesian. A real system
  would need a language detector.
- **Latency was measured on one laptop CPU.** It shows relative cost, not production numbers.
- **Evaluation scale.** The evaluation index is the 1,455-product test split. `clip_large` was only embedded for that
  split.
- **The demo searches the whole 10k sample**, not just the test split.

## Run it yourself

```bash
pip install -r requirements.txt
# put the Kaggle files in data/raw/ (styles.csv and images/)
python -m src.prepare_data                                # clean, split, sample
python -m src.embed --model clip_b32                      # embed the catalogue (cached)
python -m src.index --model clip_b32                      # build the FAISS index
python -m src.search "red checked shirt for men" --k 10   # try a query
python -m src.evaluate --config configs/experiments.yaml  # full evaluation -> eval/results/<run_id>/
pytest                                                    # tests
```

Demo locally: `python -m src.export_demo`, then `streamlit run app/app.py`. The hosted demo downloads the same
asset bundle from a Hugging Face dataset repo named by the `ASSETS_REPO` secret.

## Repository layout

```
src/
  prepare_data.py       cleaning, split, sample
  embed.py              CLIP / multilingual encoders, embedding cache
  index.py              FAISS index
  search.py             top-k search
  baselines.py          TF-IDF
  translate.py          id -> en translation
  validate_queries.py   query checks
  evaluate.py           metrics, bootstrap, runs
  export_demo.py        demo asset bundle
configs/                experiment config
eval/                   queries, results per run, figures, error categories
notebooks/              01 EDA, 02 results, 03 error analysis
app/app.py              Streamlit demo
tests/                  pytest
```

Author: Danu Tirta ([Danyou7](https://github.com/Danyou7)). Code licensed under [MIT](LICENSE); the dataset has its own MIT licence (see above).
