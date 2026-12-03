import argparse
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parents[2])
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import data_loader
import utils
from config import torch_device, xgboost_train_params
from waveform_train import as_nct, waveform_length, waveform_n_channels


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='IPS', help='IPS or MUST')
    p.add_argument('--n-splits', type=int, default=5)
    p.add_argument('--signal-length', type=int, default=0, help='0 = median waveform length')
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--xgb-rounds', type=int, default=200)
    p.add_argument('--model', choices=('rf', 'xgb'), default='xgb')
    p.add_argument('--include-basic', dest='include_basic', action='store_true')
    p.add_argument('--no-basic', dest='include_basic', action='store_false')
    p.add_argument('--only-basic', dest='only_basic', action='store_true', help='Use only basic demographic features (no CNN)')
    p.set_defaults(include_basic=True, only_basic=False)
    return p


class CNNEncoder(nn.Module):
    def __init__(self, signal_length: int, embed_dim: int = 64, in_channels: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(32, embed_dim)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        return self.fc(h)


class EncoderWithHead(nn.Module):
    def __init__(self, signal_length: int, embed_dim: int = 64, in_channels: int = 1):
        super().__init__()
        self.encoder = CNNEncoder(signal_length, embed_dim, in_channels=in_channels)
        self.head = nn.Linear(embed_dim, 1)

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z).squeeze(-1)


def train_encoder(X, y, signal_length, args):
    device = torch_device()
    X = as_nct(X)
    model = EncoderWithHead(
        signal_length, in_channels=int(X.shape[1])
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model.train()
    for epoch in range(args.epochs):
        losses = []
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            pred = model(batch_x)
            loss = loss_fn(pred, batch_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f'Epoch {epoch + 1}/{args.epochs} encoder MSE {np.mean(losses):.4f} mmol/L^2')

    return model.encoder


def extract_embeddings(encoder: CNNEncoder, X: np.ndarray, batch_size: int = 64) -> np.ndarray:
    device = torch_device()
    encoder = encoder.to(device)
    encoder.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(as_nct(X)).float()), batch_size=batch_size, shuffle=False)
    embs = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            z = encoder(batch_x)
            embs.append(z.cpu().numpy())
    return np.concatenate(embs, 0)


def main():
    args = build_parser().parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f'Using dataset: {args.dataset}')
    X_sig, D_dem, y = data_loader.load_waveform_dataset(
        dataset=args.dataset,
        signal_length=args.signal_length,
        include_basic=args.include_basic or args.only_basic,
    )
    print(
        f'Loaded {X_sig.shape[0]} samples, signal length {waveform_length(X_sig)}, '
        f'channels {waveform_n_channels(X_sig)}'
    )

    if args.only_basic:
        print('Running basic-only mode: skipping CNN encoder and using demographic features only')
        emb = np.empty((X_sig.shape[0], 0), dtype=np.float32)
    else:
        encoder = train_encoder(X_sig, y, waveform_length(X_sig), args)
        emb = extract_embeddings(encoder, X_sig)

    if args.only_basic:
        features = np.ascontiguousarray(D_dem, dtype=np.float32)
    elif args.include_basic:
        features = np.ascontiguousarray(np.concatenate([emb, D_dem], axis=1), dtype=np.float32)
    else:
        features = np.ascontiguousarray(emb, dtype=np.float32)

    model_label = 'randomforest' if args.model == 'rf' else 'xgboost'
    if args.only_basic:
        model_name = f'{model_label}-basic'
    elif args.include_basic:
        model_name = f'cnn-{model_label}'
    else:
        model_name = f'cnn-{model_label}-ppg'

    def predict_fold(train_index: np.ndarray, val_index: np.ndarray, seed: int) -> np.ndarray:
        np.random.seed(seed)
        X_train, X_val = features[train_index], features[val_index]
        y_train = y[train_index]

        if args.model == 'rf':
            model = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1)
            model.fit(X_train, y_train)
            return model.predict(X_val)

        dtrain = xgb.DMatrix(X_train, label=y_train)
        dval = xgb.DMatrix(X_val)
        params = {
            'objective': 'reg:squarederror',
            'max_depth': 4,
            'eta': 0.1,
            'subsample': 0.9,
            'colsample_bytree': 0.9,
            'seed': seed,
            **xgboost_train_params(),
        }
        booster = xgb.train(params, dtrain, num_boost_round=args.xgb_rounds, verbose_eval=False)
        return booster.predict(dval)

    utils.run_repeated_kfold_array_cv(
        y,
        predict_fold,
        model_name=model_name,
        n_splits=args.n_splits,
    )


if __name__ == '__main__':
    main()
