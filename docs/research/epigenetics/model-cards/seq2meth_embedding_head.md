# Model card: EmbeddingHeadModel: frozen embeddings -> CpG methylation

- **Model:** `seq2meth_embedding_head`
- **Kind:** Linear/MLP head on frozen sequence embeddings
- **Code:** `epigenetics/predict/model.py`
- **Summary:** Frozen precomputed sequence embeddings fed to a small trainable head; the embedding-based arm of the PIX-5240 baseline.

## Intended use

- Research baseline comparing learned-conv vs frozen-embedding features
- Benchmark substrate for leave-chromosome-out / leave-tissue-out splits

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing

## Training data

Same synthetic cohort as seq2meth_cnn (epigenetics/predict/data.py); the embedding extractor is a deterministic featurizer, not a licensed LM.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|

## Known failure modes

- Frozen embeddings cannot adapt to methylation-relevant sequence features
- Same synthetic-training caveat as seq2meth_cnn

## Fairness and privacy

Sequence-only inputs; synthetic training data.

## Reproduction

```bash
uv run python -m epigenetics.scripts.predict_demo  # on PR #787 branch until merged
```

Verification: predict_demo run on pix-5240 branch; results pending merge to staging

## Citations

- Internal model (PIX-5240)

---
*This model is a research artifact. It is not validated for any 
clinical or diagnostic purpose and makes no claim of clinical utility.*
