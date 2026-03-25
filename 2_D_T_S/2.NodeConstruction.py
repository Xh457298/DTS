import csv
from tqdm import tqdm

input_file = 'ChG-Miner_miner-chem-gene.tsv'
output_file = 'ChG-Miner_miner-chem-gene_with_DT_node.tsv'

# 用于记录唯一组合并分配序号
unique_combinations = {}
current_index = 1

# 第一步：统计所有唯一的 (Drug, Gene) 组合
with open(input_file, 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)

    for row in reader:
        if len(row) >= 2:
            drug = row[0].strip()
            gene = row[1].strip()
            key = (drug, gene)
            if key not in unique_combinations:
                unique_combinations[key] = current_index
                current_index += 1

# 第二步：重新读取文件并写入新列
with open(input_file, 'r', encoding='utf-8') as fin, \
     open(output_file, 'w', encoding='utf-8', newline='') as fout:

    reader = csv.reader(fin, delimiter='\t')
    writer = csv.writer(fout, delimiter='\t')

    # 写入新的标题行
    old_header = next(reader)
    writer.writerow(old_header + ['DT_node'])

    # 使用 tqdm 显示进度条
    total_lines = sum(1 for _ in open(input_file, 'r', encoding='utf-8'))
    fin.seek(0)
    next(reader)  # 跳过标题行

    for row in tqdm(reader, total=total_lines - 1, desc="Processing rows", unit="行"):
        if len(row) >= 2:
            drug = row[0].strip()
            gene = row[1].strip()
            key = (drug, gene)
            dt_node = unique_combinations[key]
            writer.writerow(row + [dt_node])

print(f"✅ 处理完成，结果已保存至 '{output_file}'")