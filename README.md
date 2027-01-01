# Zero-Shot Action Generalization with Limited Observations (Partial Implementation)

Abdullah Alchihabi, Hanping Zhang, Yuhong Guo (AISTATS 2025)

[[Paper (PMLR)](https://proceedings.mlr.press/v258/alchihabi25a.html)] [[arXiv](https://arxiv.org/abs/2503.08867)] [[Upstream Codebase](https://github.com/clvrai/new-actions-rl)]

> **Note:** This repository is a **partial implementation** of our paper (AGLO). It only contains the action embedding mixup modification built on top of [clvrai/new-actions-rl](https://github.com/clvrai/new-actions-rl) and does not include the full codebase. For base installation, environment setup, and original experiment commands, please refer to the [upstream README](https://github.com/clvrai/new-actions-rl/blob/master/README.md).

## Modifications from Upstream

Changes relative to `clvrai/new-actions-rl` are limited to three files:

- **`method/embedder/embedder.py`**: Added Beta-distributed Mixup augmentation for extracted action embeddings and log-variances in `Embedder.eval_embs_from_ids()`, supporting four variance-mixing modes (`rate_gaussian`, `rate_var`, `rate_square_var`, `rate_logvar`).
- **`arguments.py`**: Added `--mixup_alpha` (`float`, default `0`, disables mixup when `0`) and `--mixup_var` (`str`, default `'rate_gaussian'`).
- **`requirements.txt`**: Updated `torch==1.8.1`, `numpy==1.20`, `imageio==2.5`, `psutil==6.0.0`, and added `torch-geometric==2.3.1`.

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

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{alchihabi2025zeroshot,
  title     = {Zero-Shot Action Generalization with Limited Observations},
  author    = {Alchihabi, Abdullah and Zhang, Hanping and Guo, Yuhong},
  booktitle = {Proceedings of The 28th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  pages     = {2449--2457},
  year      = {2025},
  volume    = {258},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR}
}
```

## Acknowledgement

Adapted from [clvrai/new-actions-rl](https://github.com/clvrai/new-actions-rl) (*Generalization to New Actions in Reinforcement Learning*, Jain et al., ICML 2020).
