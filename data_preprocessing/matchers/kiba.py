# me/point_cloud_model/data_preprocessing/matchers/kiba.py

import os
import json
import re
from typing import Dict

def normalize_id(text: str) -> str:
    """
    标准化 ID 字符串：
    1. 移除所有非字母数字字符 (包括 .pdb, _, -, 空格等)
    2. 转为小写
    例如: "P31749.pdb" -> "p31749", "AKT1_HUMAN" -> "akt1human"
    """
    return re.sub(r'[^a-zA-Z0-9]', '', text).lower()

def match_kiba_proteins(proteins_file_path: str, prot_3d_dir: str) -> Dict[str, str]:
    """
    自动匹配 KIBA 数据集中的 protein ID 到 PDB 文件名。
    使用标准化字符串直接匹配，确保高准确率。

    Args:
        proteins_file_path (str): 指向 proteins.txt 的完整路径
        prot_3d_dir (str): 包含 .pdb 文件的目录路径

    Returns:
        dict: {protein_id: pdb_filename}
    """
    # 1. 读取蛋白 ID
    try:
        with open(proteins_file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()

        # 兼容 JSON 格式或纯文本列表
        if content.startswith('{') and content.endswith('}'):
            prot_raw_ids = list(json.loads(content).keys())
        else:
            # 尝试按行分割或逗号分割
            if '\n' in content:
                prot_raw_ids = [line.strip() for line in content.split('\n') if line.strip()]
            else:
                prot_raw_ids = [x.strip() for x in content.split(',') if x.strip()]

        if not prot_raw_ids:
            raise ValueError("蛋白 ID 列表为空")

    except Exception as e:
        raise RuntimeError(f"读取蛋白文件失败: {e}")

    # 2. 读取 PDB 文件
    if not os.path.isdir(prot_3d_dir):
        raise FileNotFoundError(f"PDB 目录不存在: {prot_3d_dir}")

    pdb_filenames = [f for f in os.listdir(prot_3d_dir) if f.lower().endswith(".pdb")]

    if not pdb_filenames:
        raise FileNotFoundError(f"PDB 目录中未找到 .pdb 文件: {prot_3d_dir}")

    # 3. 构建 PDB 映射字典 (标准化名 -> 原始文件名)
    # 这样可以将查找复杂度从 O(N*M) 降低到 O(N)
    pdb_map = {}
    for fname in pdb_filenames:
        name_no_ext = os.path.splitext(fname)[0]
        norm_id = normalize_id(name_no_ext)

        # 如果有重复的标准化 ID (极少见)，保留第一个遇到的
        if norm_id not in pdb_map:
            pdb_map[norm_id] = fname

    # 4. 执行匹配
    final_match_map = {}
    unmatched_prots = []

    for prot_id in prot_raw_ids:
        norm_prot_id = normalize_id(prot_id)

        if norm_prot_id in pdb_map:
            matched_fname = pdb_map[norm_prot_id]
            # 确保一对一映射 (虽然 KIBA 通常是一一对应)
            # 如果多个蛋白 ID 标准化后相同且对应同一个文件，这里会覆盖，通常符合预期
            final_match_map[prot_id] = matched_fname
        else:
            unmatched_prots.append(prot_id)

    # 5. 警告未匹配的项 (可选，用于调试)
    if unmatched_prots:
        print(f"⚠️ 警告：有 {len(unmatched_prots)} 个蛋白 ID 未找到对应的 PDB 文件。")
        print(f"   示例: {unmatched_prots[:5]}")
        print(f"   请检查 proteins.txt 中的 ID 格式与 {prot_3d_dir} 中的文件名是否一致。")

    return final_match_map


# ==================== 可选：本地测试入口 ====================
if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 指向真实 KIBA 数据位置（相对于本文件）
    script_dir = Path(__file__).parent
    # 假设目录结构: .../matchers/kiba.py -> .../data/dta/kiba/
    real_data_dir = script_dir.parent.parent / "data" / "dta" / "kiba"

    test_proteins = real_data_dir / "proteins.txt"
    test_pdb_dir = real_data_dir / "prot_3d_for_KIBA"

    # 如果默认路径不存在，尝试回退到当前目录下的 data 文件夹 (适配不同运行环境)
    if not test_proteins.exists():
        alt_data_dir = Path.cwd() / "data" / "dta" / "kiba"
        test_proteins = alt_data_dir / "proteins.txt"
        test_pdb_dir = alt_data_dir / "prot_3d_for_KIBA"

    if not test_proteins.exists():
        print(f"❌ 测试失败：找不到 proteins.txt (尝试路径: {test_proteins})", file=sys.stderr)
        sys.exit(1)

    if not test_pdb_dir.is_dir():
        print(f"❌ 测试失败：找不到 PDB 目录 (尝试路径: {test_pdb_dir})", file=sys.stderr)
        sys.exit(1)

    try:
        result = match_kiba_proteins(str(test_proteins), str(test_pdb_dir))

        # 重新统计总数以计算比率
        with open(test_proteins, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if content.startswith('{'):
                prot_total = len(json.loads(content))
            else:
                prot_total = len([l for l in content.split('\n') if l.strip()])

        pdb_total = len([f for f in test_pdb_dir.iterdir() if f.suffix.lower() == '.pdb'])

        print(f"✅ KIBA 匹配完成 | 蛋白 ID 总数：{prot_total} | PDB 文件总数：{pdb_total} | 匹配数：{len(result)}")

        if prot_total > 0:
            rate = len(result) / prot_total * 100
            print(f"📊 匹配率：{rate:.2f}%")
            if rate < 100.0:
                print("⚠️ 匹配率未达到 100%，请检查上述警告信息。")
            else:
                print("🎉 完美匹配！")

        print("\n🔍 KIBA 匹配示例（前 10 个）：")
        for i, (prot_id, pdb_fname) in enumerate(list(result.items())[:10]):
            print(f"   [{i+1}] {prot_id:15s} → {pdb_fname}")

        # 如果需要，可以在此处打印完整的 Python 字典以便复制
        # print("\n📋 Python 字典格式：")
        # print("kiba_protein_pdb_map = {")
        # for k, v in result.items():
        #     print(f"    '{k}': '{v}',")
        # print("}")

    except Exception as e:
        print(f"❌ 运行出错: {e}", file=sys.stderr)
        sys.exit(1)