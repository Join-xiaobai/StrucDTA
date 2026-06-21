import pandas as pd
import numpy as np
import open3d as o3d
import os
import json
import pickle
import torch
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from transformers import AutoTokenizer, AutoModel, AutoModelForMaskedLM
import time
from tqdm import tqdm
from tqdm.contrib import tenumerate  # 增强型枚举进度条
import multiprocessing
from multiprocessing import Pool
# 在已有导入下方添加
from matchers.davis import match_davis_proteins
from matchers.kiba import match_kiba_proteins
from matchers.chembl import match_chembl_proteins  # 关键：文件名首字母大写

# ===================== 工具函数：进度提示 =====================
def print_stage(title):
    """打印阶段标题，增强可视化"""
    print(f"\n{'='*20} {title} {'='*20}")

def print_status(msg):
    """打印状态信息"""
    print(f"[{time.strftime('%H:%M:%S')}] 📌 {msg}")

# ===================== 新增：多进程配置（核心提速）=====================
# 解决多进程pickle问题（必须加）
# 替换原来的 set_start_method 行
if os.name == 'posix':  # Linux/macOS
    try:
        multiprocessing.set_start_method('fork', force=True)
    except RuntimeError:
        pass  # 如果已设置过，忽略
# 进程数（根据CPU核心数调整，建议设为核心数的80%）
NUM_WORKERS = max(1, multiprocessing.cpu_count() - 90)
print_status(f"⚡ 多进程配置 | CPU核心数：{multiprocessing.cpu_count()} | 工作进程数：{NUM_WORKERS}")

# ===================== 新增：RDKit 导入（用于3D构象 + 描述符）=====================
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdDepictor, Descriptors, Lipinski, QED
    from rdkit.Chem.rdForceFieldHelpers import MMFFOptimizeMolecule
except ImportError:
    raise ImportError("请安装 RDKit: conda install -c conda-forge rdkit")

# ===================== 新增：BioPython 导入（用于PDB解析）=====================
try:
    from Bio.PDB import PDBParser, PDBIO, Select
except ImportError:
    raise ImportError("请安装 BioPython: pip install biopython")

import warnings
warnings.filterwarnings("ignore")

# ===================== 全局配置（全相对路径，可移植）=====================
class DTAConfig:
    """DTA数据集预处理配置类（全相对路径，支持任意目录移植）"""
    # 核心：基于当前脚本文件定位根目录（point_cloud_model）
    # 当前脚本路径：point_cloud_model/data_preprocessing/point_cloud_construction.py
    CURRENT_SCRIPT_PATH = Path(os.path.abspath(__file__))  # 当前脚本的绝对路径
    PREPROCESSING_DIR = CURRENT_SCRIPT_PATH.parent  # data_preprocessing目录
    ROOT_DIR = PREPROCESSING_DIR.parent  # point_cloud_model根目录

    # 相对路径：基于point_cloud_model根目录
    BASE_ROOT = ROOT_DIR / "data" / "dta"  # 输入数据：point_cloud_model/data/dta
    OUTPUT_ROOT = PREPROCESSING_DIR  # 输出数据：point_cloud_model/data_preprocessing/

    # 模型路径：相对当前脚本 → data_preprocessing/models/
    CHEMBERTA_DIR = PREPROCESSING_DIR / "models" / "chemberta"
    ESM2_DIR = PREPROCESSING_DIR / "models" / "esm2_t33_650M_UR50D"

    # 文件命名规范（所有数据集通用）
    DRUG_EMB_FILENAME = "drug_embeddings.pkl"
    TARGET_EMB_FILENAME = "target_embeddings.pkl"
    FEATURE_CSV_NAME = "dta_features.csv"
    POINT_CLOUD_DIR_NAME = "point_cloud"

    # 点云生成参数（统一配置）
    MAX_DRUG_ATOMS = 100
    MAX_PROT_RESIDUES = 512
    Z_OFFSET = 5.0

    # 数据集专属配置（新增数据集只需在这里加配置）
    DATASET_CONFIGS = {
        "davis": {
            "drug_file": "ligands.txt",
            "protein_file": "proteins.txt",
            "affinity_file": "Y",
            "prot_3d_dir": "prot_3d_for_Davis"
        },
        "kiba": {
            "drug_file": "ligands.txt",
            "protein_file": "proteins.txt",
            "affinity_file": "Y",
            "prot_3d_dir": "prot_3d_for_KIBA"
        },
        "chembl": {
            "drug_file": "ligands.txt",
            "protein_file": "proteins.txt",
            "affinity_file": "Y",
            "prot_3d_dir": "prot_3d_for_chembl"  # 注意首字母大写，和匹配器一致
        }
    }

    @classmethod
    def get_dataset_config(cls, dataset_name):
        """获取指定数据集的配置（不存在则抛错并提示扩展方法）"""
        dataset_name = dataset_name.lower()
        if dataset_name not in cls.DATASET_CONFIGS:
            raise ValueError(
                f"❌ 未找到{dataset_name}配置！请在DTAConfig.DATASET_CONFIGS中添加：\n"
                f"'{dataset_name}': {{\n"
                f"    'drug_file': 'ligands.txt',\n"
                f"    'protein_file': 'proteins.txt',\n"
                f"    'affinity_file': 'Y',\n"
                f"    'prot_3d_dir': 'prot_3d_for_{dataset_name.capitalize()}'\n"
                f"}}"
            )
        return cls.DATASET_CONFIGS[dataset_name]

    @classmethod
    def get_paths(cls, dataset_name):
        """获取数据集的所有路径（自动拼接相对路径）"""
        dataset_name = dataset_name.lower()
        ds_config = cls.get_dataset_config(dataset_name)

        # 输入路径（相对根目录）
        input_dir = cls.BASE_ROOT / dataset_name
        paths = {
            # 输入路径
            "input_dir": input_dir,
            "drug_file": input_dir / ds_config["drug_file"],
            "protein_file": input_dir / ds_config["protein_file"],
            "affinity_file": input_dir / ds_config["affinity_file"],
            "prot_3d_dir": input_dir / ds_config["prot_3d_dir"],

            # 输出路径（相对data_preprocessing目录）
            "output_dir": cls.OUTPUT_ROOT / dataset_name,
            "drug_emb_file": cls.OUTPUT_ROOT / dataset_name / cls.DRUG_EMB_FILENAME,
            "target_emb_file": cls.OUTPUT_ROOT / dataset_name / cls.TARGET_EMB_FILENAME,
            "feature_csv": cls.OUTPUT_ROOT / dataset_name / cls.FEATURE_CSV_NAME,
            "point_cloud_dir": cls.OUTPUT_ROOT / dataset_name / cls.POINT_CLOUD_DIR_NAME
        }

        # 确保输出目录存在
        for path in [paths["output_dir"], paths["point_cloud_dir"]]:
            path.mkdir(parents=True, exist_ok=True, mode=0o755)

        return paths

def get_protein_pdb_map(dataset_name: str, paths: dict) -> dict:
    """
    根据数据集名称，自动调用对应 matcher，返回 {protein_id: full_pdb_path}
    """
    dataset_name = dataset_name.lower()
    prot_3d_dir = paths["prot_3d_dir"]

    if not prot_3d_dir.exists():
        print_status(f"⚠️ PDB目录不存在：{prot_3d_dir}，跳过PDB匹配")
        return {}

    if dataset_name == "davis":
        raw_map = match_davis_proteins(
            proteins_file_path=str(paths["protein_file"]),
            prot_3d_dir=str(prot_3d_dir)
        )
    elif dataset_name == "kiba":
        raw_map = match_kiba_proteins(
            proteins_file_path=str(paths["protein_file"]),
            prot_3d_dir=str(prot_3d_dir)
        )
    elif dataset_name == "chembl":
        # 调用chembl匹配器（函数名小写，和文件内定义一致）
        raw_map = match_chembl_proteins(
            proteins_file_path = str(paths["protein_file"]),
            prot_3d_dir = str(prot_3d_dir)
        )
    else:
        raise ValueError(f"❌ 不支持的数据集：{dataset_name}，请实现其 matcher")

    # 将 pdb_filename 转为完整路径
    pdb_path_map = {
        prot_id: prot_3d_dir / pdb_fname
        for prot_id, pdb_fname in raw_map.items()
    }

    print_status(f"✅ {dataset_name} PDB匹配完成 | 匹配数：{len(pdb_path_map)}")
    return pdb_path_map

# ===================== 数据读取（通用化，支持所有数据集）=====================
def read_json_style_file(file_path: Path):
    """通用读取函数：处理ligands/proteins.txt的JSON风格格式"""
    if not file_path.exists():
        raise FileNotFoundError(f"❌ 文件不存在：{file_path}")

    print_status(f"读取文件：{file_path.name}")
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    # 修复JSON格式
    if not content.startswith('{'):
        content = '{' + content
    if not content.endswith('}'):
        content = content + '}'

    try:
        data_dict = json.loads(content)
    except json.JSONDecodeError as e:
        raise ValueError(f"❌ {file_path} JSON格式错误：{e}")

    print_status(f"成功读取 {len(data_dict)} 条记录")
    return data_dict

def read_drug_data(paths):
    """读取药物数据（通用，适配所有数据集）"""
    print_stage("读取药物数据")
    drug_dict = read_json_style_file(paths["drug_file"])
    df = pd.DataFrame(list(drug_dict.items()), columns=["drug_id", "smiles"])

    # 通用清洗规则
    df = df[
        (df["smiles"].notna()) &
        (df["smiles"] != "") &
        (df["smiles"].str.lower() != "nan") &
        (df["smiles"].str.strip() != "")
    ].copy().reset_index(drop=True)
    df["smiles"] = df["smiles"].str.strip()

    print_status(f"清洗后有效药物数：{len(df)}")
    return df

def read_protein_data(paths):
    """读取蛋白数据（通用，适配所有数据集）"""
    print_stage("读取蛋白数据")
    prot_dict = read_json_style_file(paths["protein_file"])
    df = pd.DataFrame(list(prot_dict.items()), columns=["protein_id", "sequence"])

    # 通用清洗规则
    df = df[
        (df["sequence"].notna()) &
        (df["sequence"] != "") &
        (df["sequence"].str.lower() != "nan") &
        (df["sequence"].str.strip() != "")
    ].copy().reset_index(drop=True)
    df["sequence"] = df["sequence"].str.strip()

    print_status(f"清洗后有效蛋白数：{len(df)}")
    return df

def read_affinity_data(paths):
    """读取亲和力矩阵（通用，pickle格式）"""
    print_stage("读取亲和力数据")
    if not paths["affinity_file"].exists():
        raise FileNotFoundError(f"❌ 亲和力文件不存在：{paths['affinity_file']}")

    print_status(f"加载亲和力矩阵：{paths['affinity_file'].name}")
    with open(paths["affinity_file"], "rb") as f:
        Y = pickle.load(f, encoding="latin1")

    # 重新对齐ID（确保和drug/protein的ID顺序一致）
    drug_dict = read_json_style_file(paths["drug_file"])
    prot_dict = read_json_style_file(paths["protein_file"])
    drug_ids = list(drug_dict.keys())
    protein_ids = list(prot_dict.keys())

    Y_df = pd.DataFrame(Y, index=drug_ids, columns=protein_ids)

    # ========== 新增：如果 Y 是 Kd（M），转换为 pKd = -log10(Kd) = -log10(Y) ==========
    if TARGET_DATASET.lower() == "davis":
        print_status("⚠️ 检测到 Davis，Y 是 Kd (nM)，正在转换为 pKd...")

        Y_np = Y_df.values.astype(np.float64)

        # 可选：过滤极端值（如 Kd > 1e5 nM 视为无效），但 Davis 通常都在 [0.01, 1e4]
        # 这里我们不过滤，直接转换
        pKd_np = 9 - np.log10(Y_np + 1e-9)  # +eps 防止 log(0)

        # 如果原始数据用 0 表示缺失（你的数据没有0，但保险起见）
        pKd_np[Y_np == 0] = np.nan

        Y_df = pd.DataFrame(pKd_np, index=drug_ids, columns=protein_ids)
        print_status("✅ Kd (nM) → pKd 转换完成")
        pKd_vals = Y_df.values[~np.isnan(Y_df.values)]
        print_status(f"✅ 转换完成 | pKd 范围: [{pKd_vals.min():.2f}, {pKd_vals.max():.2f}]")
    # ==============================================================================

    Y_long = Y_df.stack().reset_index()
    Y_long.columns = ["drug_id", "protein_id", "affinity"]
    valid_interaction = Y_long[Y_long["affinity"].notna()].reset_index(drop=True)

    print_status(f"有效药物-蛋白交互对：{len(valid_interaction)}")
    return valid_interaction

def read_raw_data(dataset_name):
    """读取数据集的所有原始数据（统一入口）"""
    print_stage(f"读取{dataset_name}原始数据")
    paths = DTAConfig.get_paths(dataset_name)
    print_status(f"数据输入目录：{paths['input_dir']}")

    drugs_df = read_drug_data(paths)
    proteins_df = read_protein_data(paths)
    interaction_df = read_affinity_data(paths)

    print_status("原始数据读取完成")
    return drugs_df, proteins_df, interaction_df, paths

# ===================== 特征计算（通用化）=====================
def compute_drug_physchem_features(smiles: str):
    """计算药物理化性质（10维，通用）"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.full(10, np.nan, dtype=np.float32)

        return np.array([
            Descriptors.MolWt(mol),           # 分子量
            Descriptors.TPSA(mol),            # 极性表面积
            Descriptors.NumHDonors(mol),      # 氢键供体
            Descriptors.NumHAcceptors(mol),   # 氢键受体
            Lipinski.NumRotatableBonds(mol),  # 可旋转键
            QED.qed(mol),                     # 药物相似性
            Descriptors.MolLogP(mol),         # 脂溶性
            mol.GetNumAtoms(),                # 原子总数
            len(Chem.GetSSSR(mol)),           # 环数量
            Descriptors.FractionCSP3(mol)     # sp3碳比例
        ], dtype=np.float32)
    except:
        return np.full(10, np.nan, dtype=np.float32)

def compute_protein_composition_features(sequence: str):
    """计算蛋白序列组成特征（6维，通用）"""
    try:
        seq = str(sequence).upper().strip()
        if not seq:
            return np.full(6, np.nan, dtype=np.float32)

        hydrophobic = set("AILMVFW")
        charged = set("DEKHR")

        return np.array([
            len(seq),
            seq.count('C'),
            sum(1 for aa in seq if aa in hydrophobic) / len(seq),
            sum(1 for aa in seq if aa in charged) / len(seq),
            seq.count('G') / len(seq),
            seq.count('P') / len(seq)
        ], dtype=np.float32)
    except:
        return np.full(6, np.nan, dtype=np.float32)

# ===================== 嵌入生成（通用化，支持所有数据集）=====================
def load_pretrained_models(config: DTAConfig):
    """加载预训练模型（单例模式，避免重复加载）"""
    print_stage("加载预训练模型")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print_status(f"使用计算设备：{device} | GPU可用: {torch.cuda.is_available()}")

    # 检查模型路径
    if not config.CHEMBERTA_DIR.exists():
        raise FileNotFoundError(
            f"❌ ChemBERTa模型目录不存在：{config.CHEMBERTA_DIR}\n"
            "请下载：git lfs clone https://huggingface.co/seyonec/ChemBERTa-zinc-base-v1"
        )
    if not config.ESM2_DIR.exists():
        raise FileNotFoundError(
            f"❌ ESM2模型目录不存在：{config.ESM2_DIR}\n"
            "请下载：git lfs clone https://huggingface.co/facebook/esm2_t33_650M_UR50D"
        )

    # 加载药物模型
    print_status("开始加载ChemBERTa模型（药物嵌入）...")
    tokenizer_drug = AutoTokenizer.from_pretrained(str(config.CHEMBERTA_DIR))
    model_drug = AutoModel.from_pretrained(str(config.CHEMBERTA_DIR)).to(device).eval()
    print_status("ChemBERTa模型加载完成")

    # 加载蛋白模型
    print_status("开始加载ESM2模型（蛋白嵌入）...")
    tokenizer_prot = AutoTokenizer.from_pretrained(str(config.ESM2_DIR))
    model_prot = AutoModelForMaskedLM.from_pretrained(
        str(config.ESM2_DIR),
        output_hidden_states=True
    ).to(device).eval()
    print_status("ESM2模型加载完成")

    return {
        "device": device,
        "drug": (tokenizer_drug, model_drug),
        "protein": (tokenizer_prot, model_prot)
    }

def generate_drug_embeddings(drugs_df, models):
    """生成药物嵌入（通用）"""
    print_stage("生成药物嵌入")
    device = models["device"]
    tokenizer, model = models["drug"]

    drug_emb_dict = {}
    failed_count = 0

    with torch.no_grad():
        for idx, row in tenumerate(drugs_df.iterrows(), desc="💊 生成药物嵌入", total=len(drugs_df)):
            _, row_data = row
            did = str(row_data["drug_id"]).strip()
            smi = str(row_data["smiles"]).strip()

            if not smi:
                failed_count += 1
                continue

            try:
                inputs = tokenizer(
                    smi,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=512
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                emb = model(**inputs).last_hidden_state[:, 0, :].cpu().numpy().flatten()
                drug_emb_dict[did] = emb

                # 每处理100个打印一次进度
                if (idx + 1) % 100 == 0:
                    print_status(f"药物嵌入进度：{idx+1}/{len(drugs_df)} | 成功：{len(drug_emb_dict)} | 失败：{failed_count}")

            except Exception as e:
                failed_count += 1
                if failed_count % 50 == 0:  # 每50个失败打印一次
                    print_status(f"警告：药物{did}嵌入生成失败 ({failed_count}次失败)：{str(e)[:50]}")
                continue

    print_status(f"药物嵌入生成完成 | 总数：{len(drugs_df)} | 成功：{len(drug_emb_dict)} | 失败：{failed_count}")
    return drug_emb_dict

def generate_protein_embeddings(proteins_df, models):
    """生成蛋白嵌入（通用）"""
    print_stage("生成蛋白嵌入")
    device = models["device"]
    tokenizer, model = models["protein"]

    target_emb_dict = {}
    failed_count = 0

    with torch.no_grad():
        for idx, row in tenumerate(proteins_df.iterrows(), desc="🧬 生成蛋白嵌入", total=len(proteins_df)):
            _, row_data = row
            pid = str(row_data["protein_id"]).strip()
            seq = str(row_data["sequence"]).strip().upper()

            if not seq:
                failed_count += 1
                continue

            try:
                inputs = tokenizer(
                    seq,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1024
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                outputs = model(**inputs)
                emb = outputs.hidden_states[-1][:, 0, :].cpu().numpy().flatten()
                target_emb_dict[pid] = emb

                # 每处理50个打印一次进度
                if (idx + 1) % 50 == 0:
                    print_status(f"蛋白嵌入进度：{idx+1}/{len(proteins_df)} | 成功：{len(target_emb_dict)} | 失败：{failed_count}")

            except Exception as e:
                failed_count += 1
                if failed_count % 20 == 0:  # 每20个失败打印一次
                    print_status(f"警告：蛋白{pid}嵌入生成失败 ({failed_count}次失败)：{str(e)[:50]}")
                continue

    print_status(f"蛋白嵌入生成完成 | 总数：{len(proteins_df)} | 成功：{len(target_emb_dict)} | 失败：{failed_count}")
    return target_emb_dict

def ensure_embeddings_exist(dataset_name):
    """检查并生成嵌入（通用入口）"""
    print_stage("检查嵌入文件")
    paths = DTAConfig.get_paths(dataset_name)

    # 检查是否已存在
    drug_emb_exists = paths["drug_emb_file"].exists()
    target_emb_exists = paths["target_emb_file"].exists()

    if drug_emb_exists and target_emb_exists:
        print_status("✅ 嵌入文件已存在，跳过生成")
        return

    print_status(f"⚠️ 嵌入文件缺失 | 药物嵌入：{'存在' if drug_emb_exists else '缺失'} | 蛋白嵌入：{'存在' if target_emb_exists else '缺失'}")
    print_status("开始生成嵌入文件...")

    drugs_df, proteins_df, _, _ = read_raw_data(dataset_name)
    models = load_pretrained_models(DTAConfig)

    # 生成并保存药物嵌入
    if not drug_emb_exists:
        drug_emb_dict = generate_drug_embeddings(drugs_df, models)
        with open(paths["drug_emb_file"], "wb") as f:
            pickle.dump(drug_emb_dict, f)
        print_status(f"✅ 药物嵌入保存至：{paths['drug_emb_file']} | 数量：{len(drug_emb_dict)}")
    else:
        print_status("✅ 药物嵌入文件已存在，跳过生成")

    # 生成并保存蛋白嵌入
    if not target_emb_exists:
        target_emb_dict = generate_protein_embeddings(proteins_df, models)
        with open(paths["target_emb_file"], "wb") as f:
            pickle.dump(target_emb_dict, f)
        print_status(f"✅ 蛋白嵌入保存至：{paths['target_emb_file']} | 数量：{len(target_emb_dict)}")
    else:
        print_status("✅ 蛋白嵌入文件已存在，跳过生成")

def load_embeddings(dataset_name):
    """加载嵌入文件（通用入口）"""
    print_stage("加载嵌入文件")
    paths = DTAConfig.get_paths(dataset_name)

    # 加载药物嵌入
    print_status(f"加载药物嵌入：{paths['drug_emb_file']}")
    with open(paths["drug_emb_file"], "rb") as f:
        drug_emb_dict = pickle.load(f)
    print_status(f"✅ 加载药物嵌入完成 | 数量：{len(drug_emb_dict)}")

    # 加载蛋白嵌入
    print_status(f"加载蛋白嵌入：{paths['target_emb_file']}")
    with open(paths["target_emb_file"], "rb") as f:
        target_emb_dict = pickle.load(f)
    print_status(f"✅ 加载蛋白嵌入完成 | 数量：{len(target_emb_dict)}")

    return drug_emb_dict, target_emb_dict

# ===================== 特征整合（通用化）=====================
def extract_all_features(drugs_df, proteins_df, interaction_df, drug_emb_dict, target_emb_dict):
    """整合所有特征（理化+嵌入，通用）"""
    print_stage("整合所有特征")

    # 合并基础数据
    print_status("开始合并基础数据（药物+蛋白+亲和力）...")
    data = pd.merge(interaction_df, drugs_df[["drug_id", "smiles"]], on="drug_id", how="inner")
    data = pd.merge(data, proteins_df[["protein_id", "sequence"]], on="protein_id", how="inner")
    print_status(f"基础数据合并完成 | 总样本数：{len(data)}")

    # 🔥 关键修复：统一 drug_id 和 protein_id 为字符串类型！
    data["drug_id"] = data["drug_id"].astype(str)
    data["protein_id"] = data["protein_id"].astype(str)

    # 1. 计算药物理化特征
    print_status("开始计算药物理化特征...")
    drug_feat_names = ["mw", "tpsa", "hdonors", "hacceptors", "rotbonds", "qed", "logp", "atoms", "rings", "fsp3"]

    # 添加进度条
    drug_feats_list = []
    for idx, smiles in tenumerate(data["smiles"].values, desc="🔬 计算药物理化特征", total=len(data)):
        drug_feats_list.append(compute_drug_physchem_features(smiles))

    drug_feats = np.stack(drug_feats_list)
    for i, name in enumerate(drug_feat_names):
        data[f"drug_{name}"] = drug_feats[:, i]
    print_status(f"✅ 药物理化特征计算完成 | 维度：{len(drug_feat_names)}")

    # 2. 计算蛋白组成特征
    print_status("开始计算蛋白组成特征...")
    prot_feat_names = ["len", "cys", "hydrophobic", "charged", "gly", "pro"]

    # 添加进度条
    prot_feats_list = []
    for idx, seq in tenumerate(data["sequence"].values, desc="🔬 计算蛋白组成特征", total=len(data)):
        prot_feats_list.append(compute_protein_composition_features(seq))

    prot_feats = np.stack(prot_feats_list)
    for i, name in enumerate(prot_feat_names):
        data[f"prot_{name}"] = prot_feats[:, i]
    print_status(f"✅ 蛋白组成特征计算完成 | 维度：{len(prot_feat_names)}")

    # 3. 计算交互特征
    print_status("开始计算交互特征...")
    data["drug_complexity"] = data["smiles"].str.len()
    data["prot_len"] = data["sequence"].str.len()
    data["drug_prot_mw_ratio"] = data["drug_mw"] / (data["prot_len"] + 1e-8)
    data["drug_logp_x_prot_hydro"] = data["drug_logp"] * data["prot_hydrophobic"]
    data["abs_tpsa_charge_diff"] = np.abs(data["drug_tpsa"] - data["prot_charged"] * 100.0)
    data["length_ratio"] = data["drug_complexity"] / np.maximum(data["prot_len"], 1e-8)
    print_status(f"✅ 交互特征计算完成 | 维度：5")

    # 4. 嵌入特征整合
    print_status("开始整合语义嵌入特征...")
    def infer_emb_dim(emb_dict, name):
        dims = {len(v) for v in emb_dict.values() if hasattr(v, '__len__') and len(v) > 0}
        if not dims:
            raise ValueError(f"❌ {name}嵌入字典为空！")
        if len(dims) > 1:
            print_status(f"⚠️ {name}嵌入维度不一致：{sorted(dims)}，使用最大值 {max(dims)}")
        return max(dims)

    drug_dim = infer_emb_dim(drug_emb_dict, "药物")
    target_dim = infer_emb_dim(target_emb_dict, "靶点")
    print_status(f"嵌入维度 | 药物：{drug_dim} | 蛋白：{target_dim}")

    # 构建药物嵌入矩阵（带进度条）
    # ========== 安全构建药物嵌入 ==========
    print_status("构建药物嵌入矩阵（安全模式）...")
    drug_embs = []
    for did in tqdm(data["drug_id"], desc="💊 药物嵌入", total=len(data)):
        key = str(did).strip()
        if key in drug_emb_dict:
            emb = np.array(drug_emb_dict[key], dtype=np.float32)
            if emb.size >= drug_dim:
                emb = emb[:drug_dim]
            else:
                emb = np.pad(emb, (0, drug_dim - emb.size), constant_values=np.nan)
        else:
            print_status(f"⚠️ 药物ID '{did}' (key='{key}') 缺失嵌入，填充NaN")
            emb = np.full(drug_dim, np.nan, dtype=np.float32)
        drug_embs.append(emb)

    drug_embs = np.stack(drug_embs)

    # ========== 安全构建蛋白嵌入 ==========
    print_status("构建蛋白嵌入矩阵（安全模式）...")
    target_embs = []
    for pid in tqdm(data["protein_id"], desc="🧬 蛋白嵌入", total=len(data)):
        key = str(pid).strip()
        if key in target_emb_dict:
            emb = np.array(target_emb_dict[key], dtype=np.float32)
            if emb.size >= target_dim:
                emb = emb[:target_dim]
            else:
                emb = np.pad(emb, (0, target_dim - emb.size), constant_values=np.nan)
        else:
            print_status(f"⚠️ 蛋白ID '{pid}' (key='{key}') 缺失嵌入，填充NaN")
            emb = np.full(target_dim, np.nan, dtype=np.float32)
        target_embs.append(emb)

    target_embs = np.stack(target_embs)

    # 嵌入特征列名
    drug_emb_cols = [f"emb_drug_{i}" for i in range(drug_dim)]
    target_emb_cols = [f"emb_target_{i}" for i in range(target_dim)]

    # 合并到数据框
    print_status("合并嵌入特征到数据框...")
    data = pd.concat([
        data,
        pd.DataFrame(drug_embs, columns=drug_emb_cols, index=data.index),
        pd.DataFrame(target_embs, columns=target_emb_cols, index=data.index)
    ], axis=1)

    total_geo_feat = len(drug_feat_names)+len(prot_feat_names)+5
    total_emb_feat = drug_dim+target_dim
    print_status(f"✅ 特征整合完成 | 理化特征：{total_geo_feat} 维 | 嵌入特征：{total_emb_feat} 维 | 总特征数：{total_geo_feat + total_emb_feat}")
    return data

# ===================== 点云生成（核心优化：真实3D构象）=====================
# 原子/氨基酸类型定义（统一管理）
ATOM_TYPES = ['C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I', 'H']
AA_TYPES = list("ACDEFGHIKLMNPQRSTVWY") + ["X"]

# ===================== 优化1：药物3D构象（MMFF94力场优化）=====================
def smiles_to_3d_coords_mmff94(smiles, max_atoms=DTAConfig.MAX_DRUG_ATOMS):
    """SMILES转真实3D坐标（MMFF94力场优化，替代原虚拟3D）"""
    try:
        # 1. SMILES转分子对象
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")

        # 2. 加氢 + 生成初始3D构象
        mol = Chem.AddHs(mol)  # MMFF94需要氢原子计算力场
        AllChem.EmbedMolecule(mol, randomSeed=42)  # 生成初始3D构象

        # 3. MMFF94力场优化（核心步骤）
        MMFFOptimizeMolecule(mol)  # 力场优化，得到真实3D坐标

        # 4. 提取重原子坐标（跳过氢原子）
        coords = []
        for atom in mol.GetAtoms():
            if len(coords) >= max_atoms:
                break
            if atom.GetAtomicNum() == 1:  # 跳过氢原子
                continue
            pos = mol.GetConformer().GetAtomPosition(atom.GetIdx())
            coords.append([pos.x, pos.y, pos.z])

        # 5. 补齐到max_atoms（缺失部分用随机坐标兜底）
        while len(coords) < max_atoms:
            coords.append(np.random.randn(3) * 0.1)  # 小幅度随机

        return np.array(coords[:max_atoms], dtype=np.float32)

    except Exception as e:
        # 降级策略：使用原虚拟3D坐标
        print_status(f"⚠️ SMILES转3D失败：{str(e)[:50]}，使用降级方案")
        return smiles_to_3d_coords_fallback(smiles, max_atoms)

def smiles_to_3d_coords_fallback(smiles, max_atoms=DTAConfig.MAX_DRUG_ATOMS):
    """降级方案：原虚拟3D坐标生成（✅ 已修复：严格跳过氢原子）"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid SMILES")

        mol = Chem.AddHs(mol)
        rdDepictor.Compute2DCoords(mol)
        conf = mol.GetConformer()
        ring_info = mol.GetRingInfo()
        atom_in_ring = [False] * mol.GetNumAtoms()

        for ring in ring_info.AtomRings():
            for idx in ring:
                atom_in_ring[idx] = True

        coords = []
        # ✅ 修复：遍历原子对象，而不是索引范围，以便检查原子类型
        for atom in mol.GetAtoms():
            if len(coords) >= max_atoms:
                break

            # 🔥 关键修复：必须跳过氢原子，与主流程和特征提取保持一致！
            if atom.GetAtomicNum() == 1:
                continue

            i = atom.GetIdx()
            pos2d = conf.GetAtomPosition(i)
            degree = atom.GetDegree()

            # 3D Z轴赋值
            if atom_in_ring[i]:
                z = 0.6
            elif degree > 2:
                z = 0.3
            else:
                z = np.random.uniform(-0.4, 0.4)

            coords.append([pos2d.x, pos2d.y, z])

        # 补齐到 max_atoms
        while len(coords) < max_atoms:
            coords.append(np.random.randn(3) * 0.1)

        return np.array(coords[:max_atoms], dtype=np.float32)

    except Exception as e:
        # 二次降级：如果连 fallback 都失败，返回全零或随机，但必须保证行数正确
        # 这里假设最坏情况，返回 max_atoms 行，但实际有效数据为0
        print_status(f"⚠️ SMILES转原虚拟3D坐标生成彻底失败：{str(e)[:50]}，返回随机噪声")
        return np.random.randn(max_atoms, 3).astype(np.float32) * 0.1

# ===================== 优化2：蛋白3D坐标（PDB真实CA原子）=====================
def pdb_to_real_point_cloud(pdb_path, max_res=DTAConfig.MAX_PROT_RESIDUES):
    """从PDB文件读取真实CA原子坐标（替代原虚拟点云）"""
    try:
        if not pdb_path.exists():
            raise FileNotFoundError(f"PDB文件不存在：{pdb_path}")

        # 解析PDB文件
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure("prot", str(pdb_path))

        coords = []
        feats = []
        aa_map = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F",
                  "GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L",
                  "MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R",
                  "SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}

        # 提取CA原子坐标和氨基酸特征
        for res in structure.get_residues():
            if len(coords) >= max_res:
                break
            if "CA" not in res:  # 只取α-碳原子
                continue

            # 真实3D坐标
            ca = res["CA"]
            coords.append([ca.coord[0], ca.coord[1], ca.coord[2]])

            # 氨基酸one-hot特征
            aa = res.get_resname()
            aa = aa_map.get(aa, "X")
            feat = [0]*len(AA_TYPES)
            feat[AA_TYPES.index(aa)] = 1
            feats.append(feat)

        # 补齐到max_res（缺失部分用虚拟坐标兜底）
        while len(coords) < max_res:
            coords.append(np.random.randn(3) * 0.1)
            feats.append([0]*len(AA_TYPES))

        return np.array(coords[:max_res], dtype=np.float32), np.array(feats[:max_res], dtype=np.float32)

    except Exception as e:
        # 降级策略：使用原虚拟点云
        print_status(f"⚠️ PDB解析失败：{str(e)[:50]}，使用降级方案")
        return seq_to_virtual_point_cloud_fallback("", max_res)

# 新增口袋筛选函数（加在pdb_to_real_point_cloud后）
def filter_pocket_points(drug_pos, prot_pos, prot_feat, cutoff=8.0, sample_idx=None):
    """筛选药物8Å内的蛋白原子（移除进度条）"""
    if len(drug_pos) == 0 or len(prot_pos) == 0:
        return prot_pos, prot_feat

    cutoff_sq = cutoff ** 2
    mask = []

    # 直接遍历，不使用进度条
    for p in prot_pos:
        dist_sq = np.sum((drug_pos - p)** 2, axis=1)
        mask.append(np.any(dist_sq < cutoff_sq))

    mask = np.array(mask)
    filtered_pos = prot_pos[mask]
    filtered_feat = prot_feat[mask]

    if len(filtered_pos) == 0:
        return prot_pos[:10], prot_feat[:10]

    return filtered_pos, filtered_feat

def seq_to_virtual_point_cloud_fallback(sequence, z_offset=DTAConfig.Z_OFFSET, max_res=DTAConfig.MAX_PROT_RESIDUES):
    """降级方案：原虚拟点云生成（兼容PDB缺失场景）"""
    seq = str(sequence).strip().upper()
    if not seq:
        seq = "A"

    n_res = min(len(seq), max_res)
    coords = []
    feats = []

    helix_aas = set("AEHIKLQRSTV")
    sheet_aas = set("FILVWY")

    for i in range(n_res):
        aa = seq[i] if seq[i] in AA_TYPES else "X"

        # 氨基酸one-hot
        feat = [0] * len(AA_TYPES)
        feat[AA_TYPES.index(aa)] = 1
        feats.append(feat)

        # 3D坐标
        if aa in helix_aas:
            x = 2.0 * np.cos(i * 0.6)
            y = 2.0 * np.sin(i * 0.6)
            z = i * 0.2 + z_offset
        elif aa in sheet_aas:
            x = (i % 2) * 3.0
            y = i * 0.3
            z = (i % 2) * 1.0 + z_offset
        else:
            x = np.random.normal(0, 1.0)
            y = np.random.normal(0, 1.0)
            z = i * 0.15 + z_offset + np.random.normal(0, 0.3)

        coords.append([x, y, z])

    return np.array(coords, dtype=np.float32), np.array(feats, dtype=np.float32)

# ===================== 原有函数兼容 =====================
def atom_to_onehot(atom):
    """原子类型转one-hot（通用）"""
    symbol = atom.GetSymbol()
    symbol = symbol if symbol in ATOM_TYPES else 'H'
    feat = [0] * len(ATOM_TYPES)
    feat[ATOM_TYPES.index(symbol)] = 1
    return feat

def get_drug_atom_features(smiles, max_atoms=DTAConfig.MAX_DRUG_ATOMS):
    """提取药物原子特征（通用）"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            mol = Chem.MolFromSmiles("CCO")

        feats = []
        for atom in mol.GetAtoms():
            # 🔥🔥🔥 关键修复：必须跳过氢原子，与坐标生成逻辑严格一致！ 🔥🔥🔥
            if atom.GetAtomicNum() == 1:  # 1 代表氢原子
                continue

            feats.append(atom_to_onehot(atom))
            if len(feats) >= max_atoms:
                break

        # 补齐到 max_atoms
        while len(feats) < max_atoms:
            feats.append([0]*len(ATOM_TYPES))

        return np.array(feats[:max_atoms], dtype=np.float32)
    except Exception as e:
        # 出错时返回全零，确保维度也是 max_atoms
        return np.array([[0]*len(ATOM_TYPES) for _ in range(max_atoms)], dtype=np.float32)

# ===================== 多进程单样本处理函数（核心提速）=====================
def process_single_sample(args):
    """
    多进程单样本处理函数
    args: (idx, row_data, pdb_files, point_cloud_dir)
    返回: (success, saved_count, skipped_count, failed_count, error_msg)
    """
    idx, row_data, pdb_path_map, point_cloud_dir = args
    try:
        # 基础校验
        drug_id = str(row_data.get("drug_id", "")).strip()
        prot_id = str(row_data.get("protein_id", "")).strip()
        smiles = str(row_data.get("smiles", "")).strip()
        sequence = str(row_data.get("sequence", "")).strip()
        affinity = row_data.get("affinity", np.nan)

        if (not drug_id or not prot_id or not smiles or len(smiles) < 2 or
            not sequence or len(sequence) < 2 or np.isnan(affinity)):
            return (False, 0, 0, 1, f"样本{idx}：基础信息缺失")

        # 生成药物点云（MMFF94优化）
        drug_coords = smiles_to_3d_coords_mmff94(smiles)
        drug_feats = get_drug_atom_features(smiles)

        # 生成蛋白点云（优先PDB真实坐标）
        if prot_id in pdb_path_map:
            prot_coords, prot_feats = pdb_to_real_point_cloud(pdb_path_map[prot_id])
        else:
            prot_coords, prot_feats = seq_to_virtual_point_cloud_fallback(sequence)

        # ========== 新增：口袋筛选核心逻辑（优化版） ==========
        # 1. 先截断蛋白坐标到1000个（减少后续距离计算量，远大于最终512的上限）
        max_temp = 1000  # 临时截断阈值，可根据需要调整
        prot_coords = prot_coords[:max_temp]  # 截断坐标到前1000个
        prot_feats = prot_feats[:max_temp]    # 同步截断特征

        # 2. 筛选药物8Å内的蛋白原子（只保留结合相关区域）
        prot_coords, prot_feats = filter_pocket_points(drug_coords, prot_coords, prot_feats, sample_idx=idx)

        # 3. 补零/截断到固定长度512（保持和原代码一致的维度，避免模型报错）
        max_res = DTAConfig.MAX_PROT_RESIDUES  # 即512
        # 坐标补零/截断
        if len(prot_coords) < max_res:
            pad_coords = np.zeros((max_res - len(prot_coords), 3), dtype=np.float32)
            prot_coords = np.vstack([prot_coords, pad_coords])
        else:
            prot_coords = prot_coords[:max_res]  # 超过512则截断

        # 特征补零/截断
        if len(prot_feats) < max_res:
            pad_feats = np.zeros((max_res - len(prot_feats), len(prot_feats[0])), dtype=np.float32)
            prot_feats = np.vstack([prot_feats, pad_feats])
        else:
            prot_feats = prot_feats[:max_res]
        # ========== 口袋筛选结束 ==========

        # 保存文件
        out_path = Path(point_cloud_dir) / f"{drug_id}_{prot_id}.npz"
        if out_path.exists():
            return (True, 1, 1, 0, "")

        np.savez_compressed(
            out_path,
            drug_pos=drug_coords.astype(np.float32),
            drug_x=drug_feats.astype(np.float32),
            protein_pos=prot_coords.astype(np.float32),
            protein_x=prot_feats.astype(np.float32),
            y=np.array([affinity], dtype=np.float32)
        )
        return (True, 1, 0, 0, "")

    except Exception as e:
        return (False, 0, 0, 1, f"样本{idx}：{repr(e)[:100]}")

# ===================== 点云生成主函数（集成多进程优化）=====================
def generate_point_cloud_data(data, paths, dataset_name):
    """生成点云数据（通用，集成真实3D构象+多进程加速）"""
    print_stage("生成点云数据")

    # 1. 保存特征CSV
    print_status("开始保存特征CSV文件...")
    geo_cols = [
        "drug_mw", "drug_tpsa", "drug_hdonors", "drug_hacceptors", "drug_rotbonds",
        "drug_qed", "drug_logp", "drug_atoms", "drug_rings", "drug_fsp3",
        "prot_len", "prot_cys", "prot_hydrophobic", "prot_charged", "prot_gly", "prot_pro",
        "drug_prot_mw_ratio", "drug_logp_x_prot_hydro", "abs_tpsa_charge_diff", "length_ratio"
    ]
    essential_cols = ["drug_id", "protein_id", "smiles", "sequence", "affinity"]
    emb_cols = [col for col in data.columns if col.startswith("emb_")]

    save_cols = [col for col in essential_cols + geo_cols + emb_cols if col in data.columns]
    data_clean = data[save_cols].copy().dropna(subset=["drug_id", "protein_id"]).reset_index(drop=True)
    # 新增：保护CSV文件不被覆盖
    if paths["feature_csv"].exists():
        print_status(f"⚠️ 特征CSV已存在：{paths['feature_csv']}，跳过保存")
    else:
        data_clean.to_csv(paths["feature_csv"], index=False, encoding="utf-8")
        print_status(f"✅ 特征CSV保存完成 | 路径：{paths['feature_csv']} | 样本数：{len(data_clean)}")

    # 2. 生成点云NPZ文件（多进程版）
    print_status(f"开始生成3D点云NPZ文件（MMFF94+PDB真实3D+多进程 × {NUM_WORKERS}）...")
    saved_count = 0
    failed_count = 0
    skipped_count = 0
    total = len(data)

    # 预加载PDB文件映射
    # 动态调用 matcher 获取精确 PDB 映射
    print_status("正在调用 matcher 进行 protein-PDB 精确匹配...")
    pdb_path_map = get_protein_pdb_map(dataset_name, paths)  # 👈 新增 dataset_name 参数！

    # 准备多进程参数
    args_list = []
    for idx, (_, row_data) in enumerate(data.iterrows()):
        args_list.append((idx, row_data, pdb_path_map, str(paths["point_cloud_dir"])))

    # 启动多进程
    with Pool(processes=NUM_WORKERS) as pool:
        # 多进程执行 + 进度条
        results = list(tqdm(
            pool.imap(process_single_sample, args_list),
            total=len(args_list),
            desc="🧬 多进程生成3D点云"
        ))

    # 统计结果
    error_msgs = []
    for res in results:
        success, s, sk, f, err = res
        saved_count += s
        skipped_count += sk
        failed_count += f
        if err:
            error_msgs.append(err)

    # 打印失败信息（每100个失败打印一次）
    if len(error_msgs) > 0 and len(error_msgs) % 100 == 0:
        for err in error_msgs[:10]:  # 只打印前10条
            print_status(f"💥 {err}")

    print_status(f"✅ 点云数据生成完成 | 总样本：{total} | 保存：{saved_count} | 跳过：{skipped_count} | 失败：{failed_count}")
    print_status(f"📁 点云保存路径：{paths['point_cloud_dir']}")
    return saved_count

# ===================== 主流程（统一入口，易扩展）=====================
def run_dta_preprocessing(dataset_name):
    """DTA数据预处理主函数（统一入口）"""
    dataset_name = dataset_name.lower()
    print(f"\n{'='*50}")
    print(f"开始DTA预处理 | 数据集：{dataset_name} | 开始时间：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*50}")
    start_time = time.time()

    try:
        # 步骤1：检查并生成嵌入
        print_stage("步骤1/5：检查并生成嵌入文件")
        ensure_embeddings_exist(dataset_name)

        # 步骤2：读取原始数据
        print_stage("步骤2/5：读取原始数据")
        drugs_df, proteins_df, interaction_df, paths = read_raw_data(dataset_name)

        # 步骤3：加载嵌入
        print_stage("步骤3/5：加载嵌入文件")
        drug_emb_dict, target_emb_dict = load_embeddings(dataset_name)

        # 步骤4：提取所有特征
        print_stage("步骤4/5：提取并整合所有特征")
        # 检查特征CSV是否已存在
        if paths["feature_csv"].exists():
            print_status(f"⚠️ 特征CSV已存在：{paths['feature_csv']}，直接加载跳过计算")
            # 直接加载已有CSV
            feature_data = pd.read_csv(paths["feature_csv"], encoding="utf-8")
            print_status(f"✅ 成功加载特征CSV | 样本数：{len(feature_data)}")
        else:
            # 正常执行特征计算
            feature_data = extract_all_features(drugs_df, proteins_df, interaction_df, drug_emb_dict, target_emb_dict)

        # 步骤5：生成点云数据
        generate_point_cloud_data(feature_data, paths, dataset_name)

        # 完成统计
        end_time = time.time()
        elapsed = end_time - start_time
        elapsed_h = elapsed // 3600
        elapsed_m = (elapsed % 3600) // 60
        elapsed_s = elapsed % 60

        print(f"\n{'='*50}")
        print(f"🎉 {dataset_name}数据集预处理完成！")
        print(f"🕒 开始时间：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
        print(f"🕒 结束时间：{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
        print(f"⏱️  总耗时：{int(elapsed_h)}小时 {int(elapsed_m)}分钟 {elapsed_s:.2f}秒")
        print(f"📁 输出目录：{paths['output_dir']}")
        print(f"{'='*50}")

    except Exception as e:
        end_time = time.time()
        elapsed = end_time - start_time
        print(f"\n{'='*50}")
        print(f"❌ 预处理失败！")
        print(f"⏱️  已运行：{elapsed:.2f}秒 ({elapsed/60:.2f}分钟)")
        print(f"❌ 错误信息：{str(e)}")
        print(f"{'='*50}")
        import traceback
        traceback.print_exc()
        raise

# ===================== 运行入口 + 路径验证 =====================
if __name__ == "__main__":
    # 先验证路径是否正确（移植后可快速检查）
    print_stage("路径验证")
    print_status(f"当前脚本路径：{DTAConfig.CURRENT_SCRIPT_PATH}")
    print_status(f"根目录（point_cloud_model）：{DTAConfig.ROOT_DIR}")
    print_status(f"输入数据目录：{DTAConfig.BASE_ROOT}")
    print_status(f"输出数据目录：{DTAConfig.OUTPUT_ROOT}")

    # 运行预处理
    TARGET_DATASET = "kiba"  # davis、kiba、chembl
    print_status(f"{TARGET_DATASET}药物文件路径：{DTAConfig.get_paths(TARGET_DATASET)['drug_file']}")
    run_dta_preprocessing(TARGET_DATASET)