import pandas as pd
import numpy as np
from tqdm import tqdm

# ====================== Step additional_dataSet: 加载数据 ======================
input_file = 'disease_DT_node_only.tsv'
output_file = 'disease_drug_feature_matrix.tsv'

print("🔄 正在加载数据...")
df = pd.read_csv(input_file, sep='\t')

# 去除可能的多余表头
if 'Disease' in df.columns and 'DT_node' in df.columns:
    df = df[['Disease', 'DT_node']]
else:
    df.columns = ['Disease', 'DT_node']
    df = df.iloc[1:].reset_index(drop=True)

print("✅ 数据加载完成，共 {} 条记录".format(len(df)))

# ====================== Step 2: 获取唯一的疾病和药物列表 ======================
unique_diseases = sorted(df['Disease'].unique())
unique_drugs = sorted(df['DT_node'].unique())

num_diseases = len(unique_diseases)
num_drugs = len(unique_drugs)

print("✅ 共 {} 个唯一疾病，{} 个唯一药物".format(num_diseases, num_drugs))

# ====================== Step 3: 创建疾病和药物的映射 ======================
disease_to_idx = {d: i for i, d in enumerate(unique_diseases)}
drug_to_idx = {t: i for i, t in enumerate(unique_drugs)}

# ====================== Step 4: 初始化零矩阵 ======================
matrix = np.zeros((num_diseases, num_drugs), dtype=int)

# ====================== Step 5: 填充矩阵（带进度条）======================
print("🔄 正在填充特征矩阵...")
for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing", ncols=80):
    disease = row['Disease']
    drug = row['DT_node']
    matrix[disease_to_idx[disease], drug_to_idx[drug]] = 1

print("✅ 特征矩阵构建完成")

# ====================== Step 6: 转换为 DataFrame 并保存 ======================
print("🔄 正在保存结果文件...")
feature_df = pd.DataFrame(matrix, index=unique_diseases, columns=unique_drugs)
feature_df.index.name = 'Disease'

feature_df.to_csv(output_file, sep='\t')
print(f"✅ 已保存到 {output_file}")