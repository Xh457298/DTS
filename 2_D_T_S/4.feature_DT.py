import csv
from tqdm import tqdm

# Step 1: 加载 DT_node 映射表
dt_node_map = {}

dt_node_file = 'ChG-Miner_miner-chem-gene_with_DT_node.tsv'
with open(dt_node_file, 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)  # 跳过标题
    for row in reader:
        drug = row[0]
        gene = row[1]
        dt_node = row[2]
        dt_node_map[(drug, gene)] = dt_node

# Step 2: 处理 filtered_DT_node.tsv，并将 DT_node 插入最前面
input_file = 'filtered_DT_node.tsv'
output_file = 'filtered_DT_node_with_DT_node_front.tsv'

with open(input_file, 'r', encoding='utf-8') as fin, \
     open(output_file, 'w', encoding='utf-8', newline='') as fout:

    reader = csv.reader(fin, delimiter='\t')
    writer = csv.writer(fout, delimiter='\t')

    # 读取并写入标题行
    old_header = next(reader)
    writer.writerow(['DT_node'] + old_header)

    total_lines = sum(1 for _ in open(input_file, 'r', encoding='utf-8')) - 1
    fin.seek(0)
    next(reader)  # 再次跳过标题行

    pbar = tqdm(reader, total=total_lines, desc="Processing", unit="行")

    for row in pbar:
        if len(row) < 2:
            continue  # 跳过无效行
        drug = row[0]
        gene = row[1]
        key = (drug, gene)
        dt_node = dt_node_map.get(key, "N/A")  # 如果找不到可以设为 N/A 或跳过
        writer.writerow([dt_node] + row)

print(f"✅ 处理完成，结果已保存至 '{output_file}'")