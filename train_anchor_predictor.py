# -*- coding: utf-8 -*-
"""
锚点预测器训练脚本
==================
当您有原始训练数据 (refined_data_v2.csv) 时，运行此脚本训练一个神经网络
来替代启发式锚点预测器，实现 (Feed, SP) → 6 个锚点 X 坐标 的精确映射。

用法:
    python train_anchor_predictor.py --data refined_data_v2.csv

训练完成后会生成 anchor_predictor.pth，app.py 会自动加载它。
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

TOTAL_POINTS = 55
INPUT_INDICES = [0, 10, 20, 30, 40, 50]


class AnchorPredictorNet(nn.Module):
    """(Feed, SP) → 6 个锚点 X 坐标"""
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 6)
        )

    def forward(self, x):
        return self.net(x)


def load_data(csv_path):
    """从 CSV 提取 (Feed, SP) → 锚点 X 坐标"""
    df = pd.read_csv(csv_path)
    groups = df.groupby('ODB_Name')

    ctx_list, anc_list = [], []
    for _, group in groups:
        group = group.sort_values('Y').reset_index(drop=True)
        if len(group) < TOTAL_POINTS:
            continue
        feed = group['Feed distance'].iloc[0]
        sp = group['Supplement pressure'].iloc[0]
        x_vals = group['X'].values[:TOTAL_POINTS]
        anchors = x_vals[INPUT_INDICES]

        ctx_list.append([feed, sp])
        anc_list.append(anchors)

    return np.array(ctx_list), np.array(anc_list)


def train(csv_path, epochs=2000, lr=1e-3, hidden_dim=128, save_path="anchor_predictor.pth"):
    print(f"正在从 {csv_path} 加载数据...")
    ctx_raw, anc_raw = load_data(csv_path)
    print(f"  样本数: {len(ctx_raw)}")
    print(f"  Feed 范围: [{ctx_raw[:,0].min():.2f}, {ctx_raw[:,0].max():.2f}]")
    print(f"  SP 范围: [{ctx_raw[:,1].min():.2f}, {ctx_raw[:,1].max():.2f}]")

    # 标准化
    s_ctx = StandardScaler()
    s_anc = StandardScaler()
    ctx_s = s_ctx.fit_transform(ctx_raw)
    anc_s = s_anc.fit_transform(anc_raw)

    # 划分
    ctx_tr, ctx_te, anc_tr, anc_te = train_test_split(
        ctx_s, anc_s, test_size=0.15, random_state=42
    )

    ctx_tr_t = torch.tensor(ctx_tr, dtype=torch.float32)
    anc_tr_t = torch.tensor(anc_tr, dtype=torch.float32)
    ctx_te_t = torch.tensor(ctx_te, dtype=torch.float32)
    anc_te_t = torch.tensor(anc_te, dtype=torch.float32)

    # 训练
    model = AnchorPredictorNet(hidden_dim=hidden_dim)
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.MSELoss()

    print(f"\n开始训练锚点预测器 (epochs={epochs})...")
    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(ctx_tr_t)
        loss = loss_fn(pred, anc_tr_t)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if (epoch + 1) % 200 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                val_pred = model(ctx_te_t)
                val_loss = loss_fn(val_pred, anc_te_t).item()

                # 还原到真实尺度
                pred_real = s_anc.inverse_transform(val_pred.numpy())
                true_real = s_anc.inverse_transform(anc_te_t.numpy())
                mae = np.abs(pred_real - true_real).mean()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = model.state_dict().copy()

            print(f"  Epoch {epoch+1:4d} | Train: {loss.item():.6f} | "
                  f"Val: {val_loss:.6f} | MAE: {mae:.4f} mm")

    # 保存
    torch.save({
        'state': best_state,
        'hidden_dim': hidden_dim,
        'scaler_ctx': s_ctx,
        'scaler_anc': s_anc,
    }, save_path)

    print(f"\n✅ 锚点预测器已保存至 {save_path}")
    print(f"   最佳验证损失: {best_val_loss:.6f}")
    print(f"   将 {save_path} 放到 app.py 同目录下即可自动加载。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="训练锚点预测器")
    parser.add_argument("--data", type=str, default="refined_data_v2.csv", help="训练数据 CSV")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--output", type=str, default="anchor_predictor.pth")
    args = parser.parse_args()

    train(args.data, args.epochs, args.lr, args.hidden, args.output)
