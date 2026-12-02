# History AI

A small Python project that combines machine learning, NLP and generative AI on history texts.

| Part | Technique | File |
|---|---|---|
| Data | 48 Wikipedia history articles (12 per era) split into ~120-word passages | `src/collect.py` |
| Machine learning | TF-IDF + Logistic Regression predicts the era of a passage (Ancient, Medieval, Early Modern, Modern) | `src/classify.py` |
| NLP | spaCy named-entity recognition and a year-sorted timeline | `src/nlp.py` |
| Generative AI | Retrieval-augmented generation (RAG): sentence embeddings find relevant passages, a language model answers from them and summarises text | `src/rag.py` |
| Interface | Streamlit app with three tabs | `app.py` |

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run

```bash
python -m src.collect          # 1. download articles -> data/corpus.jsonl  (a few minutes; requests are spaced out)
python -m src.classify         # 2. train + evaluate the era classifier
python -m src.rag --build      # 3. embed all passages (about 2 minutes on CPU)
python -m src.rag "Who founded the Maurya Empire?"
streamlit run app.py           # 4. web interface
pytest -q                      # unit tests
```

Edit `data/topics.json` to change the articles, then repeat steps 1 to 3.

## How it works

1. `collect.py` calls the Wikipedia API, drops reference sections and groups sentences into passages.
2. `classify.py` splits the data by article (`GroupShuffleSplit`), so every test passage comes from an article the model never saw. Splitting by passage instead would leak topic words such as "Mughal" and inflate the score.
3. `nlp.py` tags people, places, organisations and events, and keeps every sentence that mentions a year (`322 BCE`, `1757`), sorted in time order.
4. `rag.py` encodes passages with `all-MiniLM-L6-v2`, ranks them by cosine similarity to the question, and puts the top three in a prompt that tells the model to answer only from that context or say "I don't know".

## Results from one run (December 2026)

- Corpus: 4,465 passages from 48 articles.
- Era classifier: 74.8% accuracy on 1,143 passages from 12 held-out articles (single split, `random_state=42`). Medieval is the weakest class (F1 0.39); only one Medieval article (Byzantine Empire, 74 passages) was held out, so that number is noisy.
- With every digit hidden (`--mask-years`), accuracy is 73.2%, so the model leans mostly on vocabulary rather than dates.
- RAG spot checks, all correct against the retrieved passages: founder of the Maurya Empire (Chandragupta Maurya), cause of the Black Death (Yersinia pestis), date of the Battle of Plassey (23 June 1757). An out-of-corpus question (2022 FIFA World Cup) was refused with "I don't know". This is a handful of manual checks, not a benchmark.

## Language model options

The default is `MBZUAI/LaMini-Flan-T5-248M`, a 248M-parameter model that runs on a laptop CPU (roughly 3 to 10 seconds per answer on 2 cores; summaries take longer) and needs no API key. Its answers are short and it can miss details. Check its model card licence before any commercial use.

- Another local model: `LOCAL_LLM=google/flan-t5-base` (also tested; terser answers, weak summaries).
- A hosted model through any OpenAI-compatible chat API:

```bash
export LLM_API_KEY=...            # your key
export LLM_MODEL=...              # model name from your provider
export LLM_BASE_URL=...           # optional, defaults to https://api.openai.com/v1
```

The hosted path was not tested here because no key was available.

## Known limits

- Era labels come from the article, so a passage in "Roman Empire" that discusses its medieval legacy is still labelled Ancient.
- `en_core_web_sm` mislabels some names (for example "Ashoka" as a place). `en_core_web_trf` is more accurate but slower.
- The timeline reads bare four-digit years (1000 to 2099) and any number followed by BC, BCE, AD or CE. "AD 476" and "5th century" are not handled.

## Ideas to extend

- Compare the classifier with Naive Bayes, a linear SVM, or embeddings + Logistic Regression, using grouped cross-validation.
- Add topic modelling (LDA or BERTopic) per era.
- Build a retrieval test set and report recall@k; add a cross-encoder re-ranker.
- Generate quiz questions from retrieved passages.

## Sources

- Article text: Wikipedia, CC BY-SA 4.0, fetched through https://en.wikipedia.org/w/api.php. Each passage keeps its article URL.
- Embedding model: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Language models: https://huggingface.co/MBZUAI/LaMini-Flan-T5-248M and https://huggingface.co/google/flan-t5-base
- NER model: https://spacy.io/models/en#en_core_web_sm
