import csv
from tqdm import tqdm

# 输入/输出文件名
input_file = 'drug_gene_disease_with_DT_node.tsv'
output_file = 'disease_DT_node_only.tsv'

with open(input_file, 'r', encoding='utf-8') as fin, \
     open(output_file, 'w', encoding='utf-8', newline='') as fout:

    reader = csv.reader(fin, delimiter='\t')
    writer = csv.writer(fout, delimiter='\t')

    # 读取并处理标题行
    header = next(reader)
    writer.writerow([header[-2], header[-1]])  # 写入新标题："Disease", "DT_node"

    # 计算总行数用于进度条
    total_lines = sum(1 for _ in open(input_file, 'r', encoding='utf-8')) - 1
    fin.seek(0)
    next(reader)  # 跳过标题行

    # 处理每一行
    for row in tqdm(reader, total=total_lines, desc="Processing Rows", unit="行"):
        disease = row[2]   # 第三列
        dt_node = row[3]   # 第四列
        writer.writerow([disease, dt_node])

print(f"✅ 处理完成，结果已保存至 '{output_file}'")