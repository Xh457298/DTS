import csv
from tqdm import tqdm
import os

# 第一步：读取 ChG-Miner_miner-chem-gene.tsv，保存为集合 (drug, gene)
valid_pairs = set()

with open('ChG-Miner_miner-chem-gene.tsv', 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)  # 跳过标题行 #Drug	Gene
    for row in reader:
        if len(row) >= 2:
            drug = row[0].strip()
            gene = row[1].strip()
            valid_pairs.add((drug, gene))

# 第二步：读取 DT_node.tsv，检查前两列是否匹配
output_rows = []

# 获取总行数用于进度条
file_path = 'DT_node.tsv'
total_lines = sum(1 for _ in open(file_path, 'rb'))

with open(file_path, 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')

    # 读取并跳过标题行
    header = next(reader)
    output_rows.append(header)  # 保留标题写入输出文件

    # 使用 tqdm 显示进度条
    for row in tqdm(reader, total=total_lines - 1, desc="处理进度", unit="行"):
        if len(row) >= 2:
            drug = row[0].strip()
            gene = row[1].strip()
            if (drug, gene) in valid_pairs:
                output_rows.append(row)

# 第三步：将筛选后的结果写入新文件
with open('filtered_DT_node.tsv', 'w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerows(output_rows)

print("✅ 筛选完成，匹配的行已保存至 filtered_DT_node.tsv")