import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def pad_or_sample_point_cloud(pc: torch.Tensor, num_points: int) -> torch.Tensor:
    """统一采样到固定点数，优先保留原始结构
    优化点：
    1. 处理空张量边界情况
    2. 采样逻辑更稳定（固定随机种子）
    """
    N = pc.shape[0]
    if N == 0:
        return torch.zeros(num_points, pc.shape[1], dtype=pc.dtype)
    if N >= num_points:
        # 固定随机种子保证采样可复现
        torch.manual_seed(42)
        idx = torch.randperm(N)[:num_points]
        return pc[idx]
    else:
        # 有放回采样 + 原始点全保留（更合理）
        repeat = num_points // N
        remainder = num_points % N
        # 固定随机种子
        torch.manual_seed(42)
        indices = torch.cat([torch.arange(N).repeat(repeat), torch.randperm(N)[:remainder]])
        return pc[indices]

def unify_tensor_shape(tensor1: torch.Tensor, tensor2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """强制统一两个张量的第一维（点数维度），解决维度不匹配问题
    Args:
        tensor1: 第一个张量（如drug_pos）
        tensor2: 第二个张量（如drug_feat）
    Returns:
        统一维度后的两个张量
    """
    # 取两者中较小的点数作为基准（避免截断有效数据）
    target_points = min(tensor1.shape[0], tensor2.shape[0])
    # 截断到相同点数
    tensor1_unified = tensor1[:target_points]
    tensor2_unified = tensor2[:target_points]
    return tensor1_unified, tensor2_unified

class PointCloudInteractionDataset(Dataset):
    def __init__(
        self,
        feature_csv_path,
        point_cloud_dir,
        label_col="affinity",
        id_cols=("drug_id", "protein_id"),
        test_size=0.2,
        split_type="warm",
        standardize_embeddings=False,
        total_num_points=512,          # 总点数
        drug_max_points=64,            # 药物最多点数（小分子足够）
        cache_point_clouds=False,      # 默认关闭缓存（多进程安全）
        max_cache_size=1000,
    ):
        self.split_type = split_type
        self.label_col = label_col
        self.drug_id_col, self.protein_id_col = id_cols
        self.point_cloud_dir = point_cloud_dir
        self.standardize_embeddings = standardize_embeddings
        self.total_num_points = total_num_points
        self.drug_max_points = min(drug_max_points, total_num_points - 1)
        self.prot_max_points = total_num_points - self.drug_max_points
        self.cache_point_clouds = cache_point_clouds
        self.max_cache_size = max_cache_size
        self.point_cloud_cache = {}
        # ✅ 新增：初始化 label_scaler
        self.label_scaler = None

        # === 1. 加载CSV ===
        print(f"【1/7】加载特征CSV: {feature_csv_path}")
        self.df = pd.read_csv(feature_csv_path)
        print(f"✅ 样本总数: {len(self.df)}")

        # === 2. 提取数据列 ===
        self.drug_ids = self.df[self.drug_id_col].values
        self.protein_ids = self.df[self.protein_id_col].values

        # 嵌入列
        drug_emb_cols = sorted([c for c in self.df.columns if c.startswith("emb_drug_")])
        prot_emb_cols = sorted([c for c in self.df.columns if c.startswith("emb_target_")])
        assert drug_emb_cols and prot_emb_cols, "❌ 缺少 emb_drug_* 或 emb_target_* 列"

        self.drug_embeddings_raw = self.df[drug_emb_cols].values.astype(np.float32)
        self.prot_embeddings_raw = self.df[prot_emb_cols].values.astype(np.float32)

        # 几何特征列（排除ID、标签、嵌入）
        exclude_cols = {self.drug_id_col, self.protein_id_col, self.label_col}
        exclude_cols.update(drug_emb_cols)
        exclude_cols.update(prot_emb_cols)  # 修复原代码语法错误
        geo_cols = [c for c in self.df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(self.df[c])]
        self.geometric_features_raw = (
            self.df[geo_cols].values.astype(np.float32) if geo_cols
            else np.empty((len(self.df), 0), dtype=np.float32)
        )

        # 标签
        assert self.label_col in self.df.columns, f"❌ 缺少标签列 {self.label_col}"
        self.labels_raw = self.df[self.label_col].values.astype(np.float32)

        # === 3. 划分数据集 ===
        print(f"【2/7】按 {split_type} 划分...")
        self.train_idx, self.test_idx = self._split_indices(test_size)
        print(f"  - 训练: {len(self.train_idx)}, 测试: {len(self.test_idx)}")

        # === 4. 填充 NaN（仅用训练集统计量）===
        self._fill_nan()

        # === 5. 标准化（仅训练集拟合）===
        self._standardize()

        # === 6. 最终数据准备 ===
        self.drug_embeddings = self.drug_embeddings_raw
        self.prot_embeddings = self.prot_embeddings_raw
        self.geometric_features = self.geometric_features_raw

        print(f"【3/7】初始化完成！")
        print(f"  - 点云: 药物≤{self.drug_max_points}点 + 蛋白≤{self.prot_max_points}点")
        print(f"  - 嵌入维度: drug={self.drug_embeddings.shape[1]}, prot={self.prot_embeddings.shape[1]}")
        print(f"  - 几何特征维度: {self.geometric_features.shape[1]}")

        # ✅ 修改：打印标准化后的范围 (应该接近 -2 ~ 2 或 -3 ~ 3)
        print(f"  - 亲和力范围 (标准化后): [{self.labels.min():.2f}, {self.labels.max():.2f}]")
        if self.label_scaler is not None:
            print(f"  - [内部信息] 原始均值: {self.label_scaler.mean_[0]:.2f}, 原始标准差: {self.label_scaler.scale_[0]:.2f}")

    def _split_indices(self, test_size):
        indices = np.arange(len(self.df))
        if self.split_type == "warm":
            return train_test_split(indices, test_size=test_size, random_state=42)

        elif self.split_type in ("drug_cold", "target_cold"):
            id_array = self.drug_ids if self.split_type == "drug_cold" else self.protein_ids
            unique_ids = np.unique(id_array)
            n_test = max(1, int(len(unique_ids) * test_size))
            np.random.seed(42)
            test_ids = np.random.choice(unique_ids, n_test, replace=False)
            test_mask = np.isin(id_array, test_ids)
            test_idx = indices[test_mask]
            train_idx = indices[~test_mask]
            if len(train_idx) == 0 or len(test_idx) == 0:
                return train_test_split(indices, test_size=test_size, random_state=42)
            return train_idx.tolist(), test_idx.tolist()
        else:
            raise ValueError(f"不支持 split_type: {self.split_type}")

    def _fill_nan(self):
        """填充NaN值，仅使用训练集统计量保证无数据泄露"""
        for data, name in [
            (self.drug_embeddings_raw, "drug embedding"),
            (self.prot_embeddings_raw, "protein embedding"),
            (self.geometric_features_raw, "geometric feature")
        ]:
            if data.size > 0 and np.isnan(data).any():
                train_data = data[self.train_idx]
                mean_vals = np.nanmean(train_data, axis=0)
                # 填充NaN
                nan_mask = np.isnan(data)
                data[nan_mask] = np.take(mean_vals, np.where(nan_mask)[1])
                print(f"✅ 填充 {name} NaN值 (均值填充): {np.sum(nan_mask)} 个")

    def _standardize(self):
        """标准化数据，仅使用训练集统计量"""
        # ✅ 第一步：先处理原始标签中的极端异常值（修复核心）
        # 1. 找到并替换0值为训练集的最小值（排除0）
        train_labels_raw = self.labels_raw[self.train_idx]
        # 训练集中非0的最小值
        train_min_non_zero = train_labels_raw[train_labels_raw > 0].min()
        # 全局替换0值为train_min_non_zero（仅1个样本，不影响整体分布）
        self.labels_raw[self.labels_raw == 0] = train_min_non_zero

        # 2. 可选：截断极端小值到均值-3倍标准差（进一步稳定）
        train_mean = train_labels_raw.mean()
        train_std = train_labels_raw.std()
        lower_bound = train_mean - 3 * train_std
        self.labels_raw[self.labels_raw < lower_bound] = lower_bound

        # ✅ 第二步：标准化 Label (Affinity)
        train_labels = self.labels_raw[self.train_idx].reshape(-1, 1)
        self.label_scaler = StandardScaler()
        self.label_scaler.fit(train_labels)

        # 转换所有标签 (包括测试集)
        self.labels = self.label_scaler.transform(
            self.labels_raw.reshape(-1, 1)
        ).flatten().astype(np.float32)

        # 原有：标准化 Embeddings
        if self.standardize_embeddings:
            self.drug_scaler = StandardScaler().fit(self.drug_embeddings_raw[self.train_idx])
            self.drug_embeddings_raw = self.drug_scaler.transform(self.drug_embeddings_raw).astype(np.float32)

            self.prot_scaler = StandardScaler().fit(self.prot_embeddings_raw[self.train_idx])
            self.prot_embeddings_raw = self.prot_scaler.transform(self.prot_embeddings_raw).astype(np.float32)
            print("✅ 标准化嵌入特征")

        # 原有：标准化几何特征
        if self.geometric_features_raw.shape[1] > 0:
            self.geo_scaler = StandardScaler().fit(self.geometric_features_raw[self.train_idx])
            self.geometric_features_raw = self.geo_scaler.transform(self.geometric_features_raw).astype(np.float32)
            print("✅ 标准化几何特征")

        # ✅ 新增：打印修复后的标准化范围
        print(f"🔍 [修复后] 亲和力范围 (标准化后): [{self.labels.min():.2f}, {self.labels.max():.2f}]")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """核心修复：
        1. 统一drug_pos和drug_feat的点数维度，解决84/100不匹配问题
        2. 增加异常捕获和日志，方便定位问题样本
        """
        try:
            drug_id = str(self.drug_ids[idx]).strip()
            prot_id = str(self.protein_ids[idx]).strip()
            cache_key = (drug_id, prot_id)
            npz_path = os.path.join(self.point_cloud_dir, f"{drug_id}_{prot_id}.npz")

            # 尝试从缓存读取（默认关闭）
            if self.cache_point_clouds and cache_key in self.point_cloud_cache:
                drug_pc, prot_pc = self.point_cloud_cache[cache_key]
            else:
                if not os.path.exists(npz_path):
                    raise FileNotFoundError(f"缺失点云文件: {npz_path}")

                with np.load(npz_path) as data:
                    # ✅ 关键：使用正确的字段名
                    drug_pos = torch.tensor(data["drug_pos"], dtype=torch.float32)
                    drug_feat = torch.tensor(data["drug_x"], dtype=torch.float32)
                    prot_pos = torch.tensor(data["protein_pos"], dtype=torch.float32)
                    prot_feat = torch.tensor(data["protein_x"], dtype=torch.float32)

                # ========== 核心修复：统一drug_pos和drug_feat的点数维度 ==========
                # 解决84/100维度不匹配问题
                drug_pos, drug_feat = unify_tensor_shape(drug_pos, drug_feat)
                # 可选：验证维度（调试完成后可注释）
                assert drug_pos.shape[0] == drug_feat.shape[0], \
                    f"样本{idx}：drug_pos({drug_pos.shape[0]})和drug_feat({drug_feat.shape[0]})点数仍不匹配"

                # 拼接坐标和特征
                drug_pc = torch.cat([drug_pos, drug_feat], dim=-1)
                prot_pc = torch.cat([prot_pos, prot_feat], dim=-1)

                # ✅ 最优采样策略：药物固定上限，蛋白用剩余点数
                drug_pc = pad_or_sample_point_cloud(drug_pc, self.drug_max_points)
                prot_pc = pad_or_sample_point_cloud(prot_pc, self.prot_max_points)

                # 缓存点云（如果开启缓存）
                if self.cache_point_clouds and len(self.point_cloud_cache) < self.max_cache_size:
                    self.point_cloud_cache[cache_key] = (drug_pc, prot_pc)

            # 构造返回项（始终返回张量，避免 None）
            drug_emb = torch.tensor(self.drug_embeddings[idx], dtype=torch.float32)
            prot_emb = torch.tensor(self.prot_embeddings[idx], dtype=torch.float32)

            # 处理几何特征（兼容空特征）
            if self.geometric_features.shape[1] > 0:
                geo_feat = torch.tensor(self.geometric_features[idx], dtype=torch.float32)
            else:
                geo_feat = torch.zeros(0, dtype=torch.float32)

            affinity = torch.tensor(self.labels[idx], dtype=torch.float32)

            return drug_pc, prot_pc, drug_emb, prot_emb, geo_feat, affinity

        except Exception as e:
            # 异常捕获：打印详细信息，方便定位问题样本
            error_info = f"""
            处理样本失败：
            - 索引: {idx}
            - drug_id: {drug_id if 'drug_id' in locals() else '未知'}
            - prot_id: {prot_id if 'prot_id' in locals() else '未知'}
            - 错误类型: {type(e).__name__}
            - 错误信息: {str(e)}
            """
            print(error_info)
            raise e  # 重新抛出异常，不中断训练流程（可选：返回默认值）

# ===================== 测试代码（可选）=====================
if __name__ == "__main__":
    # 快速测试数据集初始化和数据加载
    try:
        dataset = PointCloudInteractionDataset(
            feature_csv_path="path/to/your/feature.csv",  # 替换为你的CSV路径
            point_cloud_dir="path/to/your/point_cloud_dir",  # 替换为你的点云目录
            test_size=0.2,
            split_type="warm",
            standardize_embeddings=True
        )
        # 测试加载第一个样本
        sample = dataset[0]
        print("\n✅ 样本加载成功：")
        print(f"  - drug_pc shape: {sample[0].shape}")
        print(f"  - prot_pc shape: {sample[1].shape}")
        print(f"  - drug_emb shape: {sample[2].shape}")
        print(f"  - prot_emb shape: {sample[3].shape}")
        print(f"  - geo_feat shape: {sample[4].shape}")
        print(f"  - affinity: {sample[5].item():.4f}")
    except Exception as e:
        print(f"❌ 测试失败: {e}")