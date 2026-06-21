"""
统一主入口脚本（仅 DTA 任务）

功能：
  - 自动运行数据预处理（若缺失）
  - 启动 DTA 亲和力回归训练（支持 warm / drug_cold / target_cold）
  - 所有配置集中管理，一键运行

使用方式：
  1. 确保原始数据在 ./data/dta/{dataset}/ 下（如 davis, kiba）
  2. 修改下方 `DATASET_NAME` 选择数据集
  3. 运行 `python main.py`
"""

import os
import sys
import traceback  # ←← 在文件顶部添加这一行

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# 👇 新增：让 matchers 能被找到
sys.path.insert(0, os.path.join(PROJECT_ROOT, "data_preprocessing"))

# 确保能导入同级模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ==============================================================================
# 🔧 配置区（仅需修改此处即可切换实验）
# ==============================================================================
DATASET_NAME = "kiba"  # ←←← 可选: "davis", "kiba"

# DTA 专属配置
CONFIG = {
    "dataset_name": DATASET_NAME,
    "label_col": "affinity",
    "id_cols": ["drug_id", "protein_id"],
    "training_args": {
        "split_types": ["target_cold"], # ["warm", "drug_cold", "target_cold"]
        "num_folds": 5,
        "num_epochs": 300,
        "batch_size": 64,
        "lr": 1e-4,
        "weight_decay": 1e-5,
        "patience": 50,
        "seed": 42,
    },
}

# ==============================================================================
# 📦 导入 DTA 训练函数
# ==============================================================================
from train_dta import train_with_cv as train_func


# ==============================================================================
# 🛠️ 路径构建
# ==============================================================================
def build_data_paths(dataset_name: str) -> dict:
    """
    构建 DTA 训练所需的数据路径。

    根据 point_cloud_coordinate_construction.py 的实际输出：
      - CSV: ./data_preprocessing/{dataset}/dta_features.csv
      - 点云: ./data_preprocessing/{dataset}/point_cloud/ （目录，含多个 .npz）
    """
    base_dir = os.path.join("data_preprocessing", dataset_name)
    return {
        "FEATURE_CSV_PATH": os.path.join(base_dir, "dta_features.csv"),
        "POINT_CLOUD_DIR": os.path.join(base_dir, "point_cloud"),  # ← 是目录！
    }


# ==============================================================================
# 🧠 主执行逻辑
# ==============================================================================
def main():
    print("=" * 70)
    print(f"🚀 启动 DTA 任务（数据集: {DATASET_NAME}）")
    print("=" * 70)

    data_paths = build_data_paths(DATASET_NAME)
    FEATURE_CSV_PATH = data_paths["FEATURE_CSV_PATH"]
    POINT_CLOUD_DIR = data_paths["POINT_CLOUD_DIR"]  # ✅ 正确键名

    # 检查是否需要预处理
    if os.path.exists(FEATURE_CSV_PATH) and os.path.isdir(POINT_CLOUD_DIR):
        print("✅ 预处理文件已存在，跳过预处理。")
    else:
        print("\n🔧 运行数据预处理（嵌入 + 点云生成）...")
        try:
            from data_preprocessing.point_cloud_coordinate_construction import run_dta_preprocessing
            run_dta_preprocessing(DATASET_NAME)
            print("✅ 预处理完成！\n")
        except Exception as e:
            print("\n❌ 预处理过程中发生异常，完整错误信息如下：")
            traceback.print_exc()
            return

    # 再次验证
    if not (os.path.exists(FEATURE_CSV_PATH) and os.path.isdir(POINT_CLOUD_DIR)):
        raise FileNotFoundError("❌ 预处理后仍缺少必要文件，请检查预处理脚本。")

    print("📁 特征文件 :", FEATURE_CSV_PATH)
    print("☁️  点云目录 :", POINT_CLOUD_DIR)
    print("-" * 70)

    # 启动训练
    base_save_dir = os.path.join("./result", "dta_experiment", DATASET_NAME)
    os.makedirs(base_save_dir, exist_ok=True)

    train_kwargs = {
        "FEATURE_CSV_PATH": FEATURE_CSV_PATH,
        "POINT_CLOUD_DIR": POINT_CLOUD_DIR,
        "BASE_SAVE_DIR": base_save_dir,
        "task_type": "dta",
        "label_col": "affinity",
        "id_cols": ["drug_id", "protein_id"],
    }
    train_kwargs.update(CONFIG["training_args"])

    print(f"\n🎯 开始训练 | 划分策略: {CONFIG['training_args']['split_types']}")
    print(f"💾 结果保存至: {base_save_dir}")

    train_func(**train_kwargs)  # ✅ 只调用一次

    print("\n" + "=" * 70)
    print(f"🎉 DTA 任务（{DATASET_NAME}）执行完毕！")
    print(f"📊 结果目录: {base_save_dir}")
    print("=" * 70)

# ==============================================================================
# 🏁 入口
# ==============================================================================
if __name__ == "__main__":
    main()