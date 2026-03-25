import csv
from tqdm import tqdm

# Step 1: 从 ChG-Miner_miner-chem-gene_with_dt_node.tsv 加载 (Drug, Gene) -> DT_node 映射
dt_node_map = {}

input_file = 'ChG-Miner_miner-chem-gene_with_DT_node.tsv'
with open(input_file, 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)
    for row in reader:
        drug = row[0]
        gene = row[1]
        dt_node = row[2]
        dt_node_map[(drug, gene)] = dt_node

# Step 2: 读取 drug_gene_disease.tsv，并添加 DT_node 列
input_dgd_file = 'drug_gene_disease.tsv'
output_file = 'drug_gene_disease_with_DT_node.tsv'

with open(input_dgd_file, 'r', encoding='utf-8') as fin, \
     open(output_file, 'w', encoding='utf-8', newline='') as fout:

    reader = csv.reader(fin, delimiter='\t')
    writer = csv.writer(fout, delimiter='\t')

    old_header = next(reader)
    writer.writerow(old_header + ['DT_node'])  # 写入新标题

    total_lines = sum(1 for _ in open(input_dgd_file, 'r', encoding='utf-8')) - 1
    fin.seek(0)
    next(reader)  # 跳过标题行

    for row in tqdm(reader, total=total_lines, desc="Processing DGD File", unit="行"):
        drug = row[0]
        gene = row[1]
        key = (drug, gene)
        dt_node = dt_node_map.get(key, "N/A")  # 如果找不到可以设为 N/A 或跳过
        writer.writerow(row + [dt_node])

print(f"✅ 处理完成，结果已保存至 '{output_file}'")