# Part B, Stage 3 - Neural-network challenger

All numbers come from `scripts/partB_neural.py` (seed 42). It reuses the fitted preprocessing of Stage 2 (`models/cancel_preprocessor.joblib`: `build_features` + imputation, scaling and full one-hot, learned from training data only; converted to dense arrays).

## 1. Architecture

`MLP(nn.Module)`: input 36 features -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1) (raw logit; no batch norm or ReLU after the output layer). All linear layers use He (Kaiming normal) initialisation with zero biases.

| count | parameters |
|---|---|
| linear layers: (36*64+64) + (64*32+32) + (32*1+1) | 4481 |
| batch-norm scale and shift: 2*64 + 2*32 | 192 |
| total by formula | 4673 |
| sum(p.numel() for p in model.parameters()) | 4673 |

The two counts are equal (asserted).

## 2. Loss, optimiser and training

Loss: `BCEWithLogitsLoss` (sigmoid + binary cross-entropy in one numerically stable step) with `pos_weight` = negatives/positives of the fitting part = 14.28. Optimiser: Adam (lr 1e-3, weight decay 1e-5). DataLoader: batch size 256, shuffling on. Each batch runs the five steps in order: zero gradients, forward pass, loss, backward pass, optimiser step; evaluation runs under `torch.no_grad()`. Validation: a stratified 20 % hold-out of the training set (seed 42; 1914 rows). Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC with patience 8, cap 60 epochs: training stopped at epoch **20**; best epoch **12** (validation PR-AUC 0.2904).

| epoch | train loss | val PR-AUC | learning rate |
|---|---|---|---|
| 1 | 1.305476 | 0.174915 | 0.001000 |
| 2 | 1.163952 | 0.222403 | 0.001000 |
| 3 | 1.106053 | 0.241024 | 0.001000 |
| 4 | 1.070520 | 0.261135 | 0.001000 |
| 5 | 1.039728 | 0.271272 | 0.001000 |
| 6 | 1.015607 | 0.285135 | 0.001000 |
| 7 | 0.994973 | 0.284615 | 0.001000 |
| 8 | 0.973550 | 0.288064 | 0.001000 |
| 9 | 0.954856 | 0.290240 | 0.001000 |
| 10 | 0.941145 | 0.282598 | 0.001000 |
| 11 | 0.937514 | 0.287024 | 0.001000 |
| 12 | 0.913265 | 0.290409 | 0.001000 |
| 13 | 0.900902 | 0.290276 | 0.001000 |
| 14 | 0.890313 | 0.286350 | 0.001000 |
| 15 | 0.873892 | 0.289014 | 0.001000 |
| 16 | 0.866464 | 0.285195 | 0.001000 |
| 17 | 0.844970 | 0.285524 | 0.000500 |
| 18 | 0.838427 | 0.284053 | 0.000500 |
| 19 | 0.831786 | 0.283033 | 0.000500 |
| 20 | 0.825011 | 0.283130 | 0.000500 |

Best weights saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`, reloaded into a freshly constructed model; the validation logits match to 0.00e+00 (< 1e-6, asserted).

## 3. Comparison on the same test set

The Stage 2 model uses its saved threshold (0.63, chosen on training out-of-fold predictions). The network's threshold (0.63) was chosen by the same cost rule on its **validation** predictions; the test set was not used for any choice.

| model | PR-AUC | recall | precision | cost INR/1000 | threshold |
|---|---|---|---|---|---|
| Stage 2: (e) XGBoost, scale_pos_weight | 0.334 | 0.541 | 0.237 | 5323.997 | 0.630 |
| Stage 3: MLP 64-32 | 0.308 | 0.516 | 0.222 | 5593.645 | 0.630 |

## 4. Recommendation (edit in your own words)

Serve the Stage 2 tree model. On the same test orders it has PR-AUC 0.334 versus 0.308 and costs INR 5324 against INR 5594 per 1,000 orders. The network does not beat it, while the tree model is far easier to explain with SHAP and rules, is tiny to store, scores in microseconds without a deep-learning library, and is simpler to monitor in production. A challenger that is not better and costs more to run and explain has not earned a place. Revisit if the network keeps beating it as more cancelled orders accumulate.

_(94 words)_

## 5. My own analysis

_Add 3-5 sentences in your own words._
