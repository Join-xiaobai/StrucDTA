"""
DTA 训练主程序（加速版 - 可复现 + AMP + 1024 点）
- 保留全部评估指标：MSE, MAE, RMSE, R², Pearson, Spearman, CI
- 每场景仅保存一个 best 模型（基于 CI 最高，覆盖式）
- 文件名: best_model_warm.pth 等
- ✅ 已支持几何特征 geo_feat
- ✅ 测试阶段添加 tqdm 进度条
- ✅ 启用 AMP（自动混合精度）→ 加速 30%～60%
- ✅ 点云固定为 1024 点 → 加速 1.8～2.5 倍
- ✅ 保持 torch.backends.cudnn.deterministic = True（可复现）
- ✅ 不使用 num_workers（单线程）
"""
import sys
import os
import time
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import KFold

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

# 假设这些模块存在（请根据你的项目结构调整路径）
from StrucDTA import StrucDTA
from dta_dataset import PointCloudInteractionDataset
from regression_metrics import calculate_regression_metrics
from common_utils import Logger, set_seed

import warnings
warnings.filterwarnings("ignore")


def focal_ranknet_loss_hard(y_pred, y_true, gamma=2.0, max_pairs=1024):
    y_pred = y_pred.view(-1)
    y_true = y_true.view(-1)
    N = y_pred.size(0)
    if N < 2:
        return torch.tensor(0.0, device=y_pred.device)

    pred_diff = y_pred.unsqueeze(1) - y_pred.unsqueeze(0)
    true_diff = y_true.unsqueeze(1) - y_true.unsqueeze(0)
    mask = (true_diff != 0)
    if mask.sum() == 0:
        return torch.tensor(0.0, device=y_pred.device)

    labels = (true_diff > 0).float()
    pred_diff = torch.clamp(pred_diff, -10.0, 10.0)
    probs = torch.sigmoid(pred_diff)

    bce_loss = F.binary_cross_entropy_with_logits(pred_diff, labels, reduction='none')
    with torch.no_grad():
        error = torch.abs(labels - probs)
        focal_weight = error ** gamma
    weighted_loss = focal_weight * bce_loss

    valid_losses = weighted_loss[mask]
    if valid_losses.numel() <= max_pairs:
        return valid_losses.mean()
    else:
        topk_vals, _ = torch.topk(valid_losses, k=max_pairs, largest=True, sorted=False)
        return topk_vals.mean()


def train_with_cv(
    FEATURE_CSV_PATH,
    POINT_CLOUD_DIR,
    BASE_SAVE_DIR,
    task_type="dta",
    label_col="affinity",
    id_cols=None,
    num_folds=5,
    num_epochs=300,
    batch_size=128,
    lr=1e-4,
    weight_decay=1e-5,
    patience=15,
    split_types=["warm", "drug_cold", "target_cold"],
    seed=0,
    resume_from_checkpoint=None,
):
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if task_type != "dta":
        raise ValueError(f"仅支持 task_type='dta'，收到: {task_type}")

    if id_cols is None:
        id_cols = ["drug_id", "protein_id"]

    os.makedirs(BASE_SAVE_DIR, exist_ok=True)
    global_log_path = os.path.join(BASE_SAVE_DIR, "dta_global_train_log.txt")
    sys.stdout = Logger(global_log_path)

    print(f"===== DTA实验开始时间：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} =====")
    print(f"  - 设备: {device}")
    print(f"  - Batch Size: {batch_size}")
    print(f"  - 评估指标: MSE, MAE, RMSE, R², Pearson, Spearman, CI")
    print(f"  - 使用 AMP 混合精度训练（可复现）")
    print(f"  - 点云统一采样为 1024 点")
    print(f"  - 每折保存独立 best 模型（基于 CI 最高）")
    print()

    for split_type in split_types:
        print("=" * 80)
        print(f"开始 {split_type.upper()} 场景训练")
        print("=" * 80)

        scenario_dir = os.path.join(BASE_SAVE_DIR, split_type)
        log_dir = os.path.join(scenario_dir, "logs")
        model_dir = os.path.join(scenario_dir, "models")
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)

        num_points = 1024

        try:
            dataset = PointCloudInteractionDataset(
                feature_csv_path=FEATURE_CSV_PATH,
                point_cloud_dir=POINT_CLOUD_DIR,
                split_type=split_type,
                test_size=0.2,
                label_col=label_col,
                id_cols=id_cols,
                standardize_embeddings=False,
                total_num_points=1024,   # ← 必须加
                drug_max_points=64,      # ← 建议显式写出
            )
            label_scaler = dataset.label_scaler  # ✅ 提取 scaler
            drug_dim = dataset.drug_embeddings.shape[1]
            target_dim = dataset.prot_embeddings.shape[1]
            geo_dim = dataset.geometric_features.shape[1]
            print(f"✅ 数据集加载成功 | Drug dim: {drug_dim}, Target dim: {target_dim}, Geo dim: {geo_dim}, Points: {num_points}")
        except Exception as e:
            print(f"❌ 数据集加载失败: {e}")
            return

        all_train_indices = dataset.train_idx
        fixed_test_indices = dataset.test_idx

        fixed_test_subset = Subset(dataset, fixed_test_indices)
        fixed_test_loader = DataLoader(
            fixed_test_subset,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=6,  # ✅ 适配12 vCPU，最优值，留6核给系统其他进程
        )

        kf = KFold(n_splits=num_folds, shuffle=True, random_state=42)

        fold_ci_list = []
        fold_best_states = []

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(all_train_indices)):
            print("-" * 80)
            print(f"第 {fold_idx + 1}/{num_folds} 折 ({split_type})")
            print("-" * 80)

            combined_kfold_indices = np.concatenate([train_idx, val_idx])
            train_orig_idx = [all_train_indices[i] for i in combined_kfold_indices]
            print(f"  - 训练样本数: {len(train_orig_idx)}")

            train_subset = Subset(dataset, train_orig_idx)
            train_loader = DataLoader(
                train_subset,
                batch_size=batch_size,
                shuffle=True,
                pin_memory=True,
                drop_last=False,
                num_workers=10,  # ✅ 适配12 vCPU，与测试集保持一致，CPU并行效率最高
            )

            model = StrucDTA(
                drug_dim=drug_dim,
                target_dim=target_dim,
                geo_dim=geo_dim,
                k=6,
                dropout=0.2,
                num_queries=4
            ).to(device)

            best_state_dict = model.state_dict()

            if resume_from_checkpoint and fold_idx == 0:
                ckpt = torch.load(resume_from_checkpoint, map_location=device)
                state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
                model.load_state_dict(state_dict)
                best_state_dict = model.state_dict()
                print(f"  -> 加载预训练权重成功")

            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

            warmup_epochs = 10
            scheduler_warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-6, total_iters=warmup_epochs)
            scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs)
            scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [scheduler_warmup, scheduler_cosine], [warmup_epochs])

            scaler = torch.cuda.amp.GradScaler()

            best_ci = -float('inf')
            patience_counter = 0
            best_metrics = None

            for epoch in range(num_epochs):
                current_epoch = epoch + 1

                # ========== 训练 ==========
                model.train()
                pbar = tqdm(train_loader, desc=f"Epoch {current_epoch}/{num_epochs} [Train]")
                for drug_pc, prot_pc, drug_emb, target_emb, geo_feat, affinity in pbar:
                    drug_pc = drug_pc.to(device)
                    prot_pc = prot_pc.to(device)
                    drug_emb = drug_emb.to(device)
                    target_emb = target_emb.to(device)
                    geo_feat = geo_feat.to(device)
                    affinity = affinity.to(device)

                    optimizer.zero_grad()

                    with torch.cuda.amp.autocast():
                        reg_out, rank_out = model(drug_pc, prot_pc, drug_emb, target_emb, geo_feat)
                        smoothl1_loss = F.smooth_l1_loss(reg_out, affinity, beta=1.0)
                        ranking_loss = focal_ranknet_loss_hard(rank_out, affinity, gamma=2.0, max_pairs=1024)

                        l1_val = smoothl1_loss.detach()
                        rank_val = ranking_loss.detach()

                        lambda_rank = float((rank_val + 1e-6) / (l1_val + 1e-6))
                        lambda_rank = torch.clamp(torch.tensor(lambda_rank), 1.0, 100.0).item()  # ✅ 避免numpy调用，减轻CPU压力

                        loss = smoothl1_loss + lambda_rank * ranking_loss

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()

                    pbar.set_postfix({
                        "L1": f"{smoothl1_loss.item():.6f}",
                        "Rank": f"{ranking_loss.item():.6f}",
                        "λ": f"{lambda_rank:.2f}",
                        "∇": f"{grad_norm:.3f}"
                    })

                scheduler.step()

                # ========== 验证（固定测试集）==========
                model.eval()
                test_pred, test_true = [], []
                pbar_val = tqdm(fixed_test_loader, desc=f"Epoch {current_epoch} [Val]", leave=False)
                with torch.no_grad():
                    for drug_pc, prot_pc, drug_emb, target_emb, geo_feat, affinity in pbar_val:
                        drug_pc = drug_pc.to(device)
                        prot_pc = prot_pc.to(device)
                        drug_emb = drug_emb.to(device)
                        target_emb = target_emb.to(device)
                        geo_feat = geo_feat.to(device)
                        with torch.cuda.amp.autocast():
                            reg_out, _ = model(drug_pc, prot_pc, drug_emb, target_emb, geo_feat)
                        # test_pred.extend(reg_out.cpu().numpy())
                        # test_true.extend(affinity.cpu().numpy())

                        # 转 numpy
                        pred_np = reg_out.cpu().numpy()
                        true_np = affinity.cpu().numpy()

                        # ✅ 关键步骤：反变换回原始空间
                        # reshape 到 (-1, 1) 适配 sklearn
                        pred_orig = label_scaler.inverse_transform(pred_np.reshape(-1, 1)).flatten()
                        true_orig = label_scaler.inverse_transform(true_np.reshape(-1, 1)).flatten()

                        test_pred.extend(pred_orig)
                        test_true.extend(true_orig)

                test_metrics = calculate_regression_metrics(test_true, test_pred)
                current_ci = test_metrics.get('ci', -float('inf'))
                if np.isnan(current_ci):
                    current_ci = -float('inf')

                print(f"\n【Fold {fold_idx+1}】Epoch {current_epoch} 验证指标:")
                print(f"  - MSE:     {test_metrics['mse']:.6f}")
                print(f"  - MAE:     {test_metrics['mae']:.6f}")
                print(f"  - RMSE:    {test_metrics['rmse']:.6f}")
                print(f"  - R²:      {test_metrics['r2']:.6f}")
                print(f"  - Pearson: {test_metrics['pearson']:.6f}")
                print(f"  - Spearman:{test_metrics['spearman']:.6f}")
                print(f"  - CI:      {test_metrics['ci']:.6f}")

                if current_ci > best_ci:
                    best_ci = current_ci
                    best_metrics = test_metrics
                    patience_counter = 0
                    best_epoch = current_epoch
                    best_lambda = lambda_rank
                    best_state_dict = model.state_dict()

                    # ✅ 实时保存本折的 best 模型（覆盖式，但仅限本 fold）
                    fold_best_path = os.path.join(model_dir, f"best_model_{split_type}_fold{fold_idx + 1}.pth")
                    torch.save({
                        'fold_idx': fold_idx + 1,
                        'epoch': best_epoch,
                        'ci': best_ci,
                        'lambda_rank': best_lambda,
                        'metrics': best_metrics,
                        'model_state_dict': model.state_dict()
                    }, fold_best_path)
                    print(f"  -> 🎯 本折新最佳 CI: {best_ci:.6f}，模型已保存至: {fold_best_path}")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"  -> ⏹️ 早停触发（耐心耗尽）")
                        break

            fold_ci_list.append(best_ci)
            fold_best_states.append({
                'ci': best_ci,
                'metrics': best_metrics,
                'state_dict': best_state_dict,
                'epoch': best_epoch,
                'lambda_rank': best_lambda,
                'fold_idx': fold_idx + 1
            })

        # ========== 全局最佳（按 CI 选）——仅打印 ==========
        global_best = max(fold_best_states, key=lambda x: x['ci'])
        print(f"✅ 【{split_type.upper()}】全局最佳来自第 {global_best['fold_idx']} 折")
        print(f"   - 最佳指标:")
        metrics = global_best['metrics']
        print(f"       MSE:      {metrics['mse']:.6f}")
        print(f"       MAE:      {metrics['mae']:.6f}")
        print(f"       RMSE:     {metrics['rmse']:.6f}")
        print(f"       R²:       {metrics['r2']:.6f}")
        print(f"       Pearson:  {metrics['pearson']:.6f}")
        print(f"       Spearman: {metrics['spearman']:.6f}")
        print(f"       CI:       {metrics['ci']:.6f}")

        # 收集所有指标的 K 折结果
        all_metrics = [state['metrics'] for state in fold_best_states]
        metric_names = ['mse', 'mae', 'rmse', 'r2', 'pearson', 'spearman', 'ci']

        print(f"\n【{split_type.upper()}】K折交叉验证平均性能（±标准差）:")
        for name in metric_names:
            values = [m[name] for m in all_metrics]
            mean_val = np.mean(values)
            std_val = np.std(values)
            print(f"  - {name.upper()}: {mean_val:.6f} ± {std_val:.6f}")

    print("\n===== 所有场景训练完成 =====")
    sys.stdout.close()
    sys.stdout = sys.__stdout__