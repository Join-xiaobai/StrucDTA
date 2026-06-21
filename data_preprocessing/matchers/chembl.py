# me/point_cloud_model/data_preprocessing/matchers/ChEMBL.py

import os
import json
import re

def extract_core_features(text):
    """
    提取文本的核心特征（适配ChEMBL数据集的UniProt ID/PDB/ChEMBL ID命名规则）：
    - 步骤1：转小写，统一格式
    - 步骤2：拆分所有字母数字片段（如P12931/7Z87/CHEMBL69638 → [p12931, 7z87, chembl69638]）
    - 步骤3：保留核心特征（长度≥2的片段，排除无意义后缀）
    """
    # 适配ChEMBL特征：UniProt ID（P12931）、PDB ID（7Z87）、ChEMBL ID（CHEMBL69638）、激酶名称
    processed = text.lower().replace('-', ' ').replace('_', ' ').replace('(', ' ').replace(')', ' ')
    fragments = list(set([f.strip() for f in processed.split() if f.strip()]))

    # 排除ChEMBL数据集中无意义的通用后缀
    exclude = ['pdb', 'ic50', 'ki', 'nM', 'smiles', 'chem', 'bl', 'proto', 'oncogene',
               'kinase', 'protein', 'subunit', 'catalytic', 'dna', 'dependent']
    core_features = [f for f in fragments if len(f) >= 2 and f not in exclude]

    # 补充纯字符特征（适配UniProt/PDB/ChEMBL ID的纯字母数字格式）
    pure_char = re.sub(r'[^a-zA-Z0-9]', '', text).lower()
    core_features.append(pure_char)

    return core_features


def match_chembl_proteins(proteins_file_path: str, prot_3d_dir: str) -> dict:
    """
    自动匹配 ChEMBL 数据集中的 protein ID 到 PDB 文件名（完全复用Davis模板逻辑）。

    Args:
        proteins_file_path (str): 指向 proteins.txt 的完整路径（内容为 JSON-like 字符串）
        prot_3d_dir (str): 包含 .pdb 文件的目录路径

    Returns:
        dict: {protein_id: pdb_filename}
    """
    # 1. 读取ChEMBL蛋白ID（JSON格式）
    with open(proteins_file_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    # 兼容JSON格式修复（和Davis模板保持一致）
    if not content.startswith('{'):
        content = '{' + content
    if not content.endswith('}'):
        content = content + '}'
    prot_dict = json.loads(content)
    prot_raw_ids = list(prot_dict.keys())

    # 构建蛋白特征映射（key=蛋白ID，value=核心特征列表）
    prot_feature_map = {}
    for prot_id in prot_raw_ids:
        # ChEMBL的proteins.txt值为UniProt ID，需同时提取ID和值的特征
        prot_full_text = f"{prot_id} {prot_dict[prot_id]}"
        prot_feature_map[prot_id] = extract_core_features(prot_full_text)

    # 2. 读取PDB文件并构建特征映射
    pdb_filenames = [f for f in os.listdir(prot_3d_dir) if f.lower().endswith(".pdb")]
    pdb_feature_map = {}
    for pdb_fname in pdb_filenames:
        pdb_feature_map[pdb_fname] = extract_core_features(pdb_fname)

    # 3. 第一轮匹配：基于特征交集（核心匹配逻辑，和Davis一致）
    final_match_map = {}
    used_pdb = set()
    unmatched_prot = prot_raw_ids.copy()

    for prot_id in prot_raw_ids:
        prot_feats = set(prot_feature_map[prot_id])
        best_match = None
        max_intersection = 0

        for pdb_fname in pdb_filenames:
            if pdb_fname in used_pdb:
                continue
            pdb_feats = set(pdb_feature_map[pdb_fname])
            intersection = len(prot_feats & pdb_feats)

            if intersection > max_intersection:
                max_intersection = intersection
                best_match = pdb_fname

        # ChEMBL匹配阈值：交集≥1即认为有效匹配
        if best_match and max_intersection >= 1:
            final_match_map[prot_id] = best_match
            used_pdb.add(best_match)
            unmatched_prot.remove(prot_id)

    # 4. 第二轮匹配：剩余项按顺序1:1分配（确保全覆盖，和Davis模板一致）
    unused_pdb = [f for f in pdb_filenames if f not in used_pdb]
    for i, prot_id in enumerate(unmatched_prot):
        if i < len(unused_pdb):
            final_match_map[prot_id] = unused_pdb[i]

    return final_match_map


# ==================== 可选：本地测试入口（复用Davis模板结构） ====================
if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 👇 指向ChEMBL真实数据位置（相对于 ChEMBL.py 的位置）
    script_dir = Path(__file__).parent
    real_data_dir = script_dir.parent.parent / "data" / "dta" / "chembl"
    test_proteins = real_data_dir / "proteins.txt"
    test_pdb_dir = real_data_dir / "prot_3d_for_chembl"

    # 校验文件/目录是否存在
    if not test_proteins.exists():
        print(f"❌ 测试失败：{test_proteins} 不存在", file=sys.stderr)
        sys.exit(1)
    if not test_pdb_dir.is_dir():
        print(f"❌ 测试失败：{test_pdb_dir} 不是目录", file=sys.stderr)
        sys.exit(1)

    # 执行匹配并输出结果
    result = match_chembl_proteins(str(test_proteins), str(test_pdb_dir))
    print(f"✅ 成功匹配 {len(result)} 个ChEMBL蛋白")
    print("\n📋 匹配示例（前5条）：")
    for k, v in list(result.items())[:5]:
        print(f"  {k} → {v}")