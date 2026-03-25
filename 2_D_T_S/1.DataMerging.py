import csv
from tqdm import tqdm

# Step 1: 读取 ChG-Miner_miner-chem-gene.tsv，获取 Drug -> Gene 的映射
drug_to_gene = {}

file1 = 'ChG-Miner_miner-chem-gene.tsv'

with open(file1, 'r', encoding='utf-8') as f:
    lines = f.readlines()

with open(file1, 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)  # 跳过标题行
    for row in tqdm(reader, total=len(lines) - 1, desc="Reading Drug-Gene File", unit="行"):
        if len(row) >= 2:
            drug = row[0].strip()
            gene = row[1].strip()
            drug_to_gene[drug] = gene

# Step 2: 读取 DCh-Miner_miner-disease-chemical.tsv，获取 Chemical -> Disease 的映射
chemical_to_diseases = {}

file2 = 'DCh-Miner_miner-disease-chemical.tsv'

with open(file2, 'r', encoding='utf-8') as f:
    lines = f.readlines()

with open(file2, 'r', encoding='utf-8') as f:
    reader = csv.reader(f, delimiter='\t')
    header = next(reader)  # 跳过标题行
    for row in tqdm(reader, total=len(lines) - 1, desc="Reading Disease-Chemical File", unit="行"):
        if len(row) >= 2:
            disease = row[0].strip()
            chemical = row[1].strip()
            if chemical not in chemical_to_diseases:
                chemical_to_diseases[chemical] = []
            chemical_to_diseases[chemical].append(disease)

# Step 3_T_S: 查找交集：Drug 同时出现在两个文件中
results = []

# 进度条：遍历 drug_to_gene 字典
for drug in tqdm(drug_to_gene, desc="Finding matches", unit="药物"):
    if drug in chemical_to_diseases:
        gene = drug_to_gene[drug]
        for disease in chemical_to_diseases[drug]:
            results.append([drug, gene, disease])

# Step 4: 写入结果到新的 TSV 文件
output_file = 'drug_gene_disease.tsv'

with open(output_file, 'w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f, delimiter='\t')
    writer.writerow(['Drug', 'Gene', 'Disease'])
    # 使用 tqdm 显示写入进度
    for row in tqdm(results, desc="Writing output file", unit="行"):
        writer.writerow(row)

print(f"✅ 共找到 {len(results)} 条匹配记录，已保存至 '{output_file}'")