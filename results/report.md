# Evaluation report

Generated 2026-11-26 04:26 · 34 questions (30 answerable, 4 unanswerable)

## Configuration under test

| chunk_size | chunk_overlap | chunk_strategy | embedder | embed_model | retriever | top_k | llm | llm_model | max_answer_tokens |
|---|---|---|---|---|---|---|---|---|---|
| 200 | 40 | section | lsa | tfidf-svd-256 | hybrid | 5 | extractive |  | 500 |

## Retrieval sweep (sorted by MRR)

| embedder_kind | embedder | chunking | retriever | chunks | hit@1 | hit@3 | hit@5 | recall@5 | mrr | mrr_paraphrase | ms_per_query |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lsa | tfidf-svd-256 | fixed-200 | dense | 16 | 0.867 | 0.967 | 0.967 | 0.967 | 0.906 | 0.595 | 3.500 |
| lsa | tfidf-svd-256 | section-200 | hybrid | 44 | 0.833 | 0.967 | 0.967 | 0.967 | 0.894 | 0.643 | 3.600 |
| lsa | tfidf-svd-256 | fixed-200 | hybrid | 16 | 0.833 | 0.967 | 0.967 | 0.967 | 0.894 | 0.619 | 4.100 |
| lsa | tfidf-svd-256 | section-200 | dense | 44 | 0.833 | 0.933 | 0.967 | 0.950 | 0.892 | 0.643 | 3.000 |
| lsa | tfidf-svd-256 | section-200 | bm25 | 44 | 0.833 | 0.967 | 0.967 | 0.967 | 0.883 | 0.595 | 0.700 |
| lsa | tfidf-svd-256 | fixed-400 | hybrid | 9 | 0.800 | 0.967 | 0.967 | 0.967 | 0.883 | 0.571 | 3.700 |
| lsa | tfidf-svd-256 | fixed-100 | dense | 29 | 0.833 | 0.933 | 0.933 | 0.933 | 0.878 | 0.571 | 3.100 |
| lsa | tfidf-svd-256 | fixed-100 | hybrid | 29 | 0.833 | 0.900 | 0.967 | 0.967 | 0.878 | 0.583 | 4.500 |
| lsa | tfidf-svd-256 | fixed-200 | bm25 | 16 | 0.800 | 0.933 | 0.967 | 0.967 | 0.869 | 0.619 | 0.600 |
| lsa | tfidf-svd-256 | fixed-400 | dense | 9 | 0.767 | 0.967 | 0.967 | 0.967 | 0.867 | 0.500 | 3.500 |
| lsa | tfidf-svd-256 | fixed-400 | bm25 | 9 | 0.767 | 0.967 | 0.967 | 0.967 | 0.856 | 0.524 | 0.700 |
| lsa | tfidf-svd-256 | fixed-100 | bm25 | 29 | 0.800 | 0.900 | 0.933 | 0.933 | 0.847 | 0.548 | 0.900 |

**Best:** `tfidf-svd-256` + `fixed-200` chunking + `dense` retriever (MRR 0.906, hit@1 0.867).

## Answer quality

| metric | value |
|---|---|
| backend | extractive |
| questions | 34 |
| answerable | 30 |
| unanswerable | 4 |
| hit@5 | 0.967 |
| answer_f1 | 0.319 |
| groundedness | 1.000 |
| citation_valid | 1.000 |
| cites_relevant_doc | 0.955 |
| false_abstention_rate | 0.267 |
| unanswerable_abstention_rate | 1.000 |
| answer_f1[factual] | 0.434 |
| answer_f1[multi-hop] | 0.144 |
| answer_f1[paraphrase] | 0.064 |

_No LLM judge configured (set ANTHROPIC_API_KEY or OPENAI_API_KEY); answer quality is measured with lexical metrics only._

## Per-question results

| id | type | hit@5 | f1 | grounded | abstained | ok_abstain |
|---|---|---|---|---|---|---|
| q01 | factual | 1.000 | 0.258 | 1.000 | False | True |
| q02 | factual | 1.000 | 0.174 | 1.000 | False | True |
| q03 | factual | 1.000 | 0.483 | 1.000 | False | True |
| q04 | factual | 1.000 | 0.923 | 1.000 | False | True |
| q05 | factual | 1.000 | 0.182 | 1.000 | False | True |
| q06 | factual | 1.000 | 0.571 | 1.000 | False | True |
| q07 | factual | 1.000 | 0.276 | 1.000 | False | True |
| q08 | factual | 1.000 | 0.400 | 1.000 | False | True |
| q09 | factual | 1.000 | 0.364 | 1.000 | False | True |
| q10 | factual | 1.000 | 0.552 | 1.000 | False | True |
| q11 | factual | 1.000 | 0.714 | 1.000 | False | True |
| q12 | factual | 1.000 | 0.500 | 1.000 | False | True |
| q13 | factual | 1.000 | 0.471 | 1.000 | False | True |
| q14 | factual | 1.000 | 0.512 | 1.000 | False | True |
| q15 | factual | 1.000 | 0.429 | 1.000 | False | True |
| q16 | factual | 1.000 | 0.600 | 1.000 | False | True |
| q17 | factual | 1.000 | 0.343 | 1.000 | False | True |
| q18 | factual | 1.000 | 0.182 | 1.000 | False | True |
| q19 | factual | 1.000 | 0.538 | 1.000 | False | True |
| q20 | factual | 1.000 | 0.200 | 1.000 | False | True |
| q21 | multi-hop | 1.000 | 0.000 | 0.167 | True | False |
| q22 | multi-hop | 1.000 | 0.359 | 1.000 | False | True |
| q23 | multi-hop | 1.000 | 0.074 | 0.000 | True | False |
| p01 | paraphrase | 0.000 | 0.000 | 0.167 | True | False |
| p02 | paraphrase | 1.000 | 0.000 | 0.167 | True | False |
| p03 | paraphrase | 1.000 | 0.000 | 0.167 | True | False |
| p04 | paraphrase | 1.000 | 0.000 | 0.167 | True | False |
| p05 | paraphrase | 1.000 | 0.000 | 0.000 | True | False |
| p06 | paraphrase | 1.000 | 0.000 | 0.000 | True | False |
| p07 | paraphrase | 1.000 | 0.450 | 1.000 | False | True |
| u01 | unanswerable | - | - | - | True | True |
| u02 | unanswerable | - | - | - | True | True |
| u03 | unanswerable | - | - | - | True | True |
| u04 | unanswerable | - | - | - | True | True |

## Failures to inspect

- **q02** How long are workspace invite links valid?  
  _low answer F1 (0.174)_  
  > You receive an email when the export is ready; the download link is valid for **48 hours**. [2] You can invite by email or share an invite link. [1]
- **q05** What are the limits of the Free plan?  
  _low answer F1 (0.182)_  
  > | Free       | 60                  | [2] When the trial ends, the workspace moves to the Free plan unless a paid plan has been selected. [1]
- **q18** How long is the download link for a workspace export valid?  
  _low answer F1 (0.182)_  
  > You receive an email when the export is ready; the download link is valid for **48 hours**. [1] The Owner can request a full workspace export in JSON or CSV format from **Settings → General → Export**. [1]
- **q21** We are on the Team plan and keep getting 429 errors. What is our limit and how can we get a higher one?  
  _abstained on answerable question_  
  > I don't know based on the available documents.
- **q23** I don't get Brightline direct messages in Slack even though the Slack integration is installed. What should I check?  
  _abstained on answerable question_  
  > I don't know based on the available documents.
- **p01** Can I get my money back after paying for a whole year?  
  _abstained on answerable question; no relevant document retrieved_  
  > I don't know based on the available documents.
- **p02** How do I stop people from logging in with a password?  
  _abstained on answerable question_  
  > I don't know based on the available documents.
- **p03** My upload keeps failing because the file is too big. What is the maximum size?  
  _abstained on answerable question_  
  > I don't know based on the available documents.
- **p04** Can our contractors look around the whole workspace?  
  _abstained on answerable question_  
  > I don't know based on the available documents.
- **p05** What happens to our data after we close our account?  
  _abstained on answerable question_  
  > I don't know based on the available documents.
- **p06** Someone else changed a task while I was editing it and I got an error. What happened?  
  _abstained on answerable question_  
  > I don't know based on the available documents.
