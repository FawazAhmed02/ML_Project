"""FT-Transformer (Gorishniy et al., 2021, "Revisiting Deep Learning Models for
Tabular Data") wrapped as a scikit-learn classifier, so it can be tuned,
evaluated and explained with exactly the same code as the other models.

How it works, in short:
  1. Every column becomes a token (a learned vector of size d_block).
  2. A [CLS] token is added; transformer blocks let all tokens attend to each other.
  3. The [CLS] token is mapped to one number (logit) -> probability of denial.
"""
import copy

import numpy as np
import pandas as pd
import torch
from rtdl_revisiting_models import FTTransformer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FTTransformerClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, numeric, categorical, n_blocks=2, d_block=128,
                 attention_dropout=0.15, ffn_dropout=0.1, residual_dropout=0.0,
                 lr=3e-4, weight_decay=1e-5, batch_size=512, max_epochs=60,
                 patience=6, val_fraction=0.15, random_state=42, device="auto",
                 verbose=False):
        self.numeric = numeric
        self.categorical = categorical
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.attention_dropout = attention_dropout
        self.ffn_dropout = ffn_dropout
        self.residual_dropout = residual_dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state
        self.device = device
        self.verbose = verbose

    # ----- preprocessing (fitted on training data only) -------------------
    def _fit_preprocessing(self, X: pd.DataFrame):
        self.num_imputer_ = SimpleImputer(strategy="median").fit(X[self.numeric])
        # Quantile transform: map each value to its rank, then to a bell curve.
        # Robust to the heavy outliers in income / loan amount.
        self.quantile_ = QuantileTransformer(output_distribution="normal", n_quantiles=1000,
                                             random_state=self.random_state)
        self.quantile_.fit(self.num_imputer_.transform(X[self.numeric]))
        self.cat_imputer_ = SimpleImputer(strategy="most_frequent").fit(X[self.categorical])
        self.cat_encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        self.cat_encoder_.fit(self.cat_imputer_.transform(X[self.categorical]))
        self.cardinalities_ = [len(c) for c in self.cat_encoder_.categories_]

    def _tensors(self, X):
        X = pd.DataFrame(X, columns=self.numeric + self.categorical) if not isinstance(X, pd.DataFrame) else X
        x_num = self.quantile_.transform(self.num_imputer_.transform(X[self.numeric]))
        x_cat = self.cat_encoder_.transform(self.cat_imputer_.transform(X[self.categorical]))
        x_cat = np.clip(x_cat, 0, None)  # an unseen category falls back to index 0
        return (torch.as_tensor(x_num, dtype=torch.float32),
                torch.as_tensor(x_cat, dtype=torch.long))

    # ----- training ---------------------------------------------------------
    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        y = np.asarray(y).astype(np.float32)
        X_tr, X_es, y_tr, y_es = train_test_split(
            X, y, test_size=self.val_fraction, stratify=y, random_state=self.random_state)
        self._fit_preprocessing(X_tr)
        dev = _device(self.device)

        self.model_ = FTTransformer(
            n_cont_features=len(self.numeric), cat_cardinalities=self.cardinalities_, d_out=1,
            n_blocks=self.n_blocks, d_block=self.d_block, attention_n_heads=8,
            attention_dropout=self.attention_dropout, ffn_d_hidden=None,
            ffn_d_hidden_multiplier=4 / 3, ffn_dropout=self.ffn_dropout,
            residual_dropout=self.residual_dropout,
        ).to(dev)
        opt = torch.optim.AdamW(self.model_.make_parameter_groups(), lr=self.lr,
                                weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()

        xn, xc = self._tensors(X_tr)
        xn, xc, yt = xn.to(dev), xc.to(dev), torch.as_tensor(y_tr).to(dev)
        gen = torch.Generator().manual_seed(self.random_state)

        best_loss, best_state, bad_epochs = np.inf, None, 0
        self.history_ = []
        for epoch in range(1, self.max_epochs + 1):
            self.model_.train()
            order = torch.randperm(len(yt), generator=gen).to(dev)
            for i in range(0, len(order), self.batch_size):
                idx = order[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model_(xn[idx], xc[idx]).squeeze(-1), yt[idx])
                loss.backward()
                opt.step()

            # Early stopping on a held-aside part of the training data.
            es_loss = log_loss(y_es, self._predict_pos(X_es, dev))
            self.history_.append({"epoch": epoch, "val_log_loss": es_loss})
            if self.verbose:
                print(f"  epoch {epoch:3d}  val log-loss {es_loss:.4f}")
            if es_loss < best_loss - 1e-4:
                best_loss, best_state, bad_epochs = es_loss, copy.deepcopy(self.model_.state_dict()), 0
                self.best_epoch_ = epoch
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.to("cpu").eval()  # store on CPU so the saved model runs anywhere
        self.classes_ = np.array([0, 1])
        return self

    # ----- prediction -------------------------------------------------------
    @torch.no_grad()
    def _predict_pos(self, X, dev=None):
        dev = dev or torch.device("cpu")
        self.model_.eval()
        xn, xc = self._tensors(X)
        out = []
        for i in range(0, len(xn), 4096):
            logits = self.model_(xn[i:i + 4096].to(dev), xc[i:i + 4096].to(dev)).squeeze(-1)
            out.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(out)

    def predict_proba(self, X):
        p = self._predict_pos(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
