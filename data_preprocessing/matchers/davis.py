# me/point_cloud_model/data_preprocessing/matchers/davis.py

import os
import json
import re

def extract_core_features(text):
    """
    提取文本的核心特征（覆盖所有命名变体）：
    - 步骤1：转小写，统一格式
    - 步骤2：拆分所有字母数字片段（如abl1(e255k)-phosphorylated → [abl1, e255k, phosphorylated]）
    - 步骤3：保留核心特征（长度≥2的片段，排除无意义后缀）
    """
    processed = text.lower().replace('-', ' ').replace('_', ' ').replace('(', ' ').replace(')', ' ')
    fragments = list(set([f.strip() for f in processed.split() if f.strip()]))
    exclude = ['pdb', 'phosphorylated', 'nonphosphorylated', 'kindom', 'n', 'c', 'terminal', 'pfalciparum', 'mtuberculosis']
    core_features = [f for f in fragments if len(f) >= 2 and f not in exclude]
    pure_char = re.sub(r'[^a-zA-Z0-9]', '', text).lower()
    core_features.append(pure_char)
    return core_features


def match_davis_proteins(proteins_file_path: str, prot_3d_dir: str) -> dict:
    """
    自动匹配 Davis 数据集中的 protein ID 到 PDB 文件名。

    Args:
        proteins_file_path (str): 指向 proteins.txt 的完整路径（内容为 JSON-like 字符串）
        prot_3d_dir (str): 包含 .pdb 文件的目录路径

    Returns:
        dict: {protein_id: pdb_filename}
    """
    # 1. 读取蛋白ID
    with open(proteins_file_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    if not content.startswith('{'):
        content = '{' + content
    if not content.endswith('}'):
        content = content + '}'
    prot_dict = json.loads(content)
    prot_raw_ids = list(prot_dict.keys())

    prot_feature_map = {}
    for prot_id in prot_raw_ids:
        prot_feature_map[prot_id] = extract_core_features(prot_id)

    # 2. 读取PDB文件
    pdb_filenames = [f for f in os.listdir(prot_3d_dir) if f.lower().endswith(".pdb")]
    pdb_feature_map = {}
    for pdb_fname in pdb_filenames:
        pdb_feature_map[pdb_fname] = extract_core_features(pdb_fname)

    # 3. 匹配
    final_match_map = {}
    used_pdb = set()
    unmatched_prot = prot_raw_ids.copy()

    # 第一轮：基于特征交集匹配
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
        if best_match and max_intersection >= 1:
            final_match_map[prot_id] = best_match
            used_pdb.add(best_match)
            unmatched_prot.remove(prot_id)

    # 第二轮：剩余项按顺序1:1分配（确保全覆盖）
    unused_pdb = [f for f in pdb_filenames if f not in used_pdb]
    for i, prot_id in enumerate(unmatched_prot):
        if i < len(unused_pdb):
            final_match_map[prot_id] = unused_pdb[i]

    return final_match_map


# ==================== 可选：本地测试入口 ====================
if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 👇 指向真实数据位置（相对于 davis.py 的位置）
    script_dir = Path(__file__).parent
    real_data_dir = script_dir.parent.parent / "data" / "dta" / "davis"
    test_proteins = real_data_dir / "proteins.txt"
    test_pdb_dir = real_data_dir / "prot_3d_for_Davis"

    if not test_proteins.exists():
        print(f"❌ 测试失败：{test_proteins} 不存在", file=sys.stderr)
        sys.exit(1)
    if not test_pdb_dir.is_dir():
        print(f"❌ 测试失败：{test_pdb_dir} 不是目录", file=sys.stderr)
        sys.exit(1)

    result = match_davis_proteins(str(test_proteins), str(test_pdb_dir))
    print(f"✅ 成功匹配 {len(result)} 个蛋白")
    print("\n📋 示例：")
    for k, v in list(result.items())[:5]:
        print(f"  {k} → {v}")