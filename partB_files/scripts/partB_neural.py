"""Part B Stage 3 - PyTorch neural challenger to the Stage 2 cancellation model.
Run from the repository root (after partB_cancel.py):  PYTHONPATH=. python scripts/partB_neural.py
Writes reports/partB_neural_challenger.md and models/cancel_mlp.pt.
"""
import json
import os
import random

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import md_table, SEED

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(1)
FN_COST, FP_COST = 120.0, 15.0
R = []
def w(*l): R.extend(l)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
X_tr_raw, y_all = train.drop(columns=["cancelled"]), train["cancelled"].to_numpy().astype(np.float32)
X_te_raw, y_te = test.drop(columns=["cancelled"]), test["cancelled"].to_numpy()

# same fitted preprocessing as Stage 2 (build_features + column transformer, full one-hot), converted to dense arrays
prep = joblib.load("models/cancel_preprocessor.joblib")
A_all = np.asarray(prep.transform(X_tr_raw), dtype=np.float32)
A_te = np.asarray(prep.transform(X_te_raw), dtype=np.float32)
idx_fit, idx_val = train_test_split(np.arange(len(y_all)), test_size=0.2, stratify=y_all, random_state=SEED)
Xf, yf, Xv, yv = A_all[idx_fit], y_all[idx_fit], A_all[idx_val], y_all[idx_val]
d = Xf.shape[1]
print(f"Input features {d}; fit {len(yf)} rows, validation {len(yv)} rows (stratified 20 %)")

# ------------------------------------------------------------------ Task 17: model
class MLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)                       # no batch norm, no ReLU on the output layer
        self.act = nn.ReLU()
        for lin in (self.fc1, self.fc2, self.out):        # He (Kaiming) initialisation
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)
    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))               # linear -> batch norm -> ReLU
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                     # raw logit

model = MLP(d)
by_formula = (d * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + 2 * 64 + 2 * 32
by_sum = sum(p.numel() for p in model.parameters())
assert by_formula == by_sum
print(f"Parameter count: by formula {by_formula} == sum(p.numel()) {by_sum}")

# ------------------------------------------------------------------ Task 18-19: loss, optimiser, loop
pos_w = float((yf == 0).sum() / (yf == 1).sum())
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(torch.from_numpy(Xf), torch.from_numpy(yf)), batch_size=256, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))
Xv_t = torch.from_numpy(Xv)

def val_logits(m):
    m.eval()
    with torch.no_grad():                                 # evaluation without gradient tracking
        return m(Xv_t)

best_pr, best_epoch, patience, wait, hist = -1.0, 0, 8, 0, []
os.makedirs("models", exist_ok=True)
for epoch in range(1, 61):
    model.train()
    tot = 0.0
    for xb, yb in loader:
        opt.zero_grad()                                   # 1. zero the gradients
        logits = model(xb)                                # 2. forward pass
        loss = criterion(logits, yb)                      # 3. loss
        loss.backward()                                   # 4. backward pass
        opt.step()                                        # 5. optimiser step
        tot += loss.item() * len(yb)
    tr_loss = tot / len(yf)
    pr = average_precision_score(yv, torch.sigmoid(val_logits(model)).numpy())
    lr = opt.param_groups[0]["lr"]
    hist.append({"epoch": epoch, "train loss": tr_loss, "val PR-AUC": pr, "learning rate": lr})
    sched.step(pr)
    if pr > best_pr:
        best_pr, best_epoch, wait = pr, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
        best_val_logits = val_logits(model).clone()       # in-memory logits of the best weights
        model.train()
    else:
        wait += 1
        if wait >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val PR-AUC {best_pr:.4f})")
            break
stopped = epoch
hist_df = pd.DataFrame(hist)

# reload into a fresh model and check the logits
fresh = MLP(d)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
diff = (val_logits(fresh) - best_val_logits).abs().max().item()
assert diff < 1e-6
best_logits = val_logits(fresh)
print(f"Checkpoint reload: max |logit difference| = {diff:.2e} (< 1e-6)")

# ------------------------------------------------------------------ Task 21: comparison on the test set
def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000
def op_point(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"PR-AUC": average_precision_score(y, p), "recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else 0.0,
            "cost INR/1000": cost_per_1000(y, pred), "threshold": t}

# NN threshold: lowest cost on the VALIDATION predictions (never on the test set)
p_val = torch.sigmoid(best_logits).numpy()
ths = np.round(np.arange(0.05, 0.9501, 0.01), 2)
vc = [cost_per_1000(yv, (p_val >= t).astype(int)) for t in ths]
t_nn = float(ths[int(np.argmin(vc))])
fresh.eval()
with torch.no_grad():
    p_te_nn = torch.sigmoid(fresh(torch.from_numpy(A_te))).numpy()
# Stage 2 model at its saved threshold
thr = json.load(open("models/cancel_threshold.json"))
s2 = joblib.load("models/cancel_pipeline.joblib")
p_te_s2 = s2.predict_proba(X_te_raw)[:, 1]
cmp_df = pd.DataFrame([{"model": f"Stage 2: {thr['model']}", **op_point(y_te, p_te_s2, thr["threshold"])},
                       {"model": "Stage 3: MLP 64-32", **op_point(y_te, p_te_nn, t_nn)}])
print(cmp_df.to_string(index=False))

nn_better = cmp_df.loc[1, "cost INR/1000"] < cmp_df.loc[0, "cost INR/1000"] and cmp_df.loc[1, "PR-AUC"] > cmp_df.loc[0, "PR-AUC"]
rec = (f"Serve the {'neural network' if nn_better else 'Stage 2 tree model'}. On the same test orders it has PR-AUC {cmp_df.loc[1 if nn_better else 0, 'PR-AUC']:.3f} "
       f"versus {cmp_df.loc[0 if nn_better else 1, 'PR-AUC']:.3f} and costs INR {cmp_df.loc[1 if nn_better else 0, 'cost INR/1000']:.0f} against INR {cmp_df.loc[0 if nn_better else 1, 'cost INR/1000']:.0f} per 1,000 orders. "
       + ("The gain justifies the extra effort, but the network is harder to explain, so keep SHAP-style monitoring on the tree model as a reference."
          if nn_better else
          "The network does not beat it, while the tree model is far easier to explain with SHAP and rules, is tiny to store, scores in microseconds without a deep-learning library, and is simpler to monitor in production. A challenger that is not better and costs more to run and explain has not earned a place.")
       + " Revisit if the network keeps beating it as more cancelled orders accumulate.")
rec_words = len(rec.split())
assert rec_words <= 150
w("# Part B, Stage 3 - Neural-network challenger", "",
  "All numbers come from `scripts/partB_neural.py` (seed 42). It reuses the fitted preprocessing of Stage 2 (`models/cancel_preprocessor.joblib`: `build_features` + imputation, scaling and full one-hot, learned from training data only; converted to dense arrays).", "",
  "## 1. Architecture", "",
  f"`MLP(nn.Module)`: input {d} features -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1) (raw logit; no batch norm or ReLU after the output layer). All linear layers use He (Kaiming normal) initialisation with zero biases.", "",
  md_table(pd.DataFrame({"count": ["linear layers: (%d*64+64) + (64*32+32) + (32*1+1)" % d, "batch-norm scale and shift: 2*64 + 2*32", "total by formula", "sum(p.numel() for p in model.parameters())"],
                         "parameters": [(d * 64 + 64) + (64 * 32 + 32) + (32 + 1), 2 * 64 + 2 * 32, by_formula, by_sum]})), "",
  "The two counts are equal (asserted).", "",
  "## 2. Loss, optimiser and training", "",
  f"Loss: `BCEWithLogitsLoss` (sigmoid + binary cross-entropy in one numerically stable step) with `pos_weight` = negatives/positives of the fitting part = {pos_w:.2f}. Optimiser: Adam (lr 1e-3, weight decay 1e-5). "
  "DataLoader: batch size 256, shuffling on. Each batch runs the five steps in order: zero gradients, forward pass, loss, backward pass, optimiser step; evaluation runs under `torch.no_grad()`. "
  f"Validation: a stratified 20 % hold-out of the training set (seed 42; {len(yv)} rows). Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). "
  f"Early stopping on validation PR-AUC with patience 8, cap 60 epochs: training stopped at epoch **{stopped}**; best epoch **{best_epoch}** (validation PR-AUC {best_pr:.4f}).", "",
  md_table(hist_df, "{:.6f}"), "",
  f"Best weights saved with `torch.save(model.state_dict(), \"models/cancel_mlp.pt\")`, reloaded into a freshly constructed model; the validation logits match to {diff:.2e} (< 1e-6, asserted).", "",
  "## 3. Comparison on the same test set", "",
  f"The Stage 2 model uses its saved threshold ({thr['threshold']:.2f}, chosen on training out-of-fold predictions). The network's threshold ({t_nn:.2f}) was chosen by the same cost rule on its **validation** predictions; the test set was not used for any choice.", "",
  md_table(cmp_df, "{:.3f}"), "",
  "## 4. Recommendation (edit in your own words)", "", rec, "", f"_({rec_words} words)_", "",
  "## 5. My own analysis", "", "_Add 3-5 sentences in your own words._", "")
with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
    f.write("\n".join(R))
print("Wrote reports/partB_neural_challenger.md")
