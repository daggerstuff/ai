# Model card: SequenceCNN: 1-2kb window -> CpG methylation baseline

- **Model:** `seq2meth_cnn`
- **Kind:** Convolutional neural network (sequence -> beta)
- **Code:** `epigenetics/predict/model.py`
- **Summary:** One-hot CNN over 1-2kb windows with a per-position head gathered at the target CpG; coverage-aware masked beta loss.

## Intended use

- Research baseline for sequence-to-methylation prediction (PIX-5240)
- Benchmark substrate for leave-chromosome-out / leave-tissue-out splits

## Out-of-scope use

- Clinical, diagnostic, or prognostic use of any kind
- Use on data from assays, genome builds, or cohorts outside those evaluated
- Use as a standalone measurement without the stated preprocessing
- Absolute beta calibration: outputs are ranking-quality, not clinically calibrated

## Training data

Synthetic cohort only (epigenetics/predict/data.py): random sequence + planted GCGCGC motif, CpG sites, tissue offsets. Real ENCODE/IHEC training data is ops-gated; no public-methylome claims are made.

## Evaluation summary

Numbers below are rendered live from `epigenetics/results/*.json`; manifest hashes identify the exact evaluation manifests.

| record model | task | split | seed | metrics | manifest |
|---|---|---|---|---|---|

## Known failure modes

- Trained on synthetic motif signal; transfer to real sequence is unvalidated
- Per-position head sees only local window context; distal regulators invisible
- Masked-loss handles missing coverage but not systematic dropout bias

## Fairness and privacy

Sequence-only inputs; synthetic training data contains no personal information.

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
