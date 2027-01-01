# Zero-Shot Action Generalization with Limited Observations

> Forked from [`clvrai/new-actions-rl`](https://github.com/clvrai/new-actions-rl).
> This repository is a **partial implementation** of the AGLO method, containing only the action embedding mixup modification.

Please refer to the original [README](https://github.com/clvrai/new-actions-rl/blob/master/README.md) for installation, environment setup, and original experiment commands, and to [Modifications](#modifications) below for details.

## Modifications

Following files have been modified:

### `method/embedder/`

- `embedder.py` — Added Beta-distributed Mixup augmentation for extracted action embeddings and log-variances in `Embedder.eval_embs_from_ids()`, supporting four variance-mixing modes: `rate_gaussian`, `rate_var`, `rate_square_var`, and `rate_logvar`.

### `arguments.py`

- Added `--mixup_alpha` and `--mixup_var` arguments:
  - **`--mixup_alpha`**: Default value is `0` (`float`). Disables mixup when set to `0`.
  - **`--mixup_var`**: Default value is `'rate_gaussian'` (`str`). Selects the variance-mixing mode (`rate_gaussian`, `rate_var`, `rate_square_var`, or `rate_logvar`).

## Usage

Follow the upstream pipeline, and enable embedding mixup via `--mixup_alpha` (and optionally `--mixup_var`) when generating embeddings:

```bash
python main.py \
  --env-name <ENV_NAME> \
  --play-env-name <PLAY_ENV_NAME> \
  --load-emb-model-file <EMB_MODEL_NAME> \
  --save-embeddings-file <EMB_FILE_NAME> \
  --mixup_alpha 0.4 \
  --mixup_var rate_gaussian \
  --prefix main
```

## Citation

```bibtex
@inproceedings{alchihabi2025zeroshot,
  title     = {Zero-Shot Action Generalization with Limited Observations},
  author    = {Alchihabi, Abdullah and Zhang, Hanping and Guo, Yuhong},
  booktitle = {International Conference on Artificial Intelligence and Statistics (AISTATS)},
  year      = {2025}
}
```

## Acknowledgement

Adapted from [`clvrai/new-actions-rl`](https://github.com/clvrai/new-actions-rl) (*Generalization to New Actions in Reinforcement Learning*, Jain et al., ICML 2020).
