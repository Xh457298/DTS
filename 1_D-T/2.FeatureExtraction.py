import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from gensim.models import Word2Vec
import os
import networkx as nx
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm  # 进度条库

# ====================== Step 0: 工具函数 - 记录日志 ======================
def log_print(msg):
    print(msg)

# ====================== Step 1: 加载原始数据 ======================
log_print("Loading data...")
df = pd.read_csv('ChG-Miner_miner-chem-gene.tsv', sep='\t', header=None, names=['#Drug', 'Gene'])
log_print(f"Total interactions: {len(df)}")

# ====================== Step 2: 构建交互图（节点名加上 D_ 和 G_ 前缀）======================
log_print("Building interaction graph...")
G = nx.Graph()

for _, row in df.iterrows():
    drug_node = 'D_' + row['#Drug']
    gene_node = 'G_' + row['Gene']
    G.add_edge(drug_node, gene_node)

# ====================== Step 3_T_S: 加载 Node2Vec 模型 ======================
NODE2VEC_MODEL_PATH = "node2vec_model.bin"
log_print("Loading pre-trained Node2Vec model...")

model_wv = Word2Vec.load(NODE2VEC_MODEL_PATH)
embedding_dict = {node: model_wv.wv[node] for node in model_wv.wv.index_to_key}

# ====================== Step 4: 构造输入特征函数 ======================
def get_pair_embedding(drug_node, gene_node):
    return np.concatenate([embedding_dict[drug_node], embedding_dict[gene_node]])

# ====================== Step 5: 构造所有 Drug-Gene 对（保留原始名称）======================
log_print("Generating all drug-gene pairs...")

drug_nodes = [n for n in G.nodes if n.startswith('D_')]
gene_nodes = [n for n in G.nodes if n.startswith('G_')]

# 获取原始药物和基因 ID（去掉 D_ / G_ 前缀）
original_drugs = [d[2:] for d in drug_nodes]
original_genes = [g[2:] for g in gene_nodes]

all_pairs_with_prefix = []
all_original_pairs = []

for drug_node in drug_nodes:
    original_drug = drug_node[2:]
    for gene_node in gene_nodes:
        original_gene = gene_node[2:]
        all_pairs_with_prefix.append((drug_node, gene_node))
        all_original_pairs.append((original_drug, original_gene))

log_print(f"Total pairs generated: {len(all_original_pairs)}")

# ====================== Step 6: 构造输入特征 ======================
X_all = np.array([get_pair_embedding(d, g) for d, g in all_pairs_with_prefix])

# ====================== Step 7: 定义模型结构（必须与训练时完全一致）======================
class Transform(nn.Module):
    def __init__(self, input_dim):
        super(Transform, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(1)

# 提取中间层输出函数
def get_intermediate_output(model, x):
    for layer in list(model.net.children())[:4]:  # Linear(256, 64)
        x = layer(x)
    return x

# ====================== Step 8: 加载训练好的模型 ======================
input_dim = X_all.shape[1]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log_print(f"Using device: {device}")

model_path = "./best_model/best_model_by_AUC.pth"
log_print(f"Loading trained model from {model_path}...")

model = Transform(input_dim).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ====================== Step 9: 推理并提取第二层输出 ======================
batch_size = 64
X_tensor_cpu = torch.tensor(X_all, dtype=torch.float32)
dataset = TensorDataset(X_tensor_cpu)
loader = DataLoader(dataset, batch_size=batch_size)

second_layer_outputs = []

with torch.no_grad():
    # 使用 tqdm 包裹 dataloader，并设置描述信息
    pbar = tqdm(loader, desc="Extracting intermediate outputs", total=len(loader))
    for batch in pbar:
        inputs = batch[0].to(device)  # 每个 batch 单独放到 GPU
        intermediate_output = get_intermediate_output(model, inputs)
        second_layer_outputs.append(intermediate_output.cpu().numpy())

        # 可选：更新进度条描述（显示当前处理的 batch 数）
        # pbar.set_postfix({"Batch": f"{pbar.n}/{pbar.total}"})

# 合并所有 batch 的结果
second_layer_outputs = np.concatenate(second_layer_outputs, axis=0)

# ====================== Step 10: 构建 DataFrame 并保存为 TSV 文件（带进度条）======================
output_file = "DT_node.tsv"

log_print("Saving to TSV file with progress bar...")

# 写入 TSV 文件
with open(output_file, 'w', encoding='utf-8') as f:
    # 写入表头
    header = ['Drug', 'Gene'] + [f"dim_{i+1}" for i in range(64)]
    f.write('\t'.join(header) + '\n')

    # 使用 tqdm 显示进度条
    for idx, (drug, gene) in enumerate(tqdm(all_original_pairs, total=len(all_original_pairs))):
        vec = second_layer_outputs[idx].tolist()
        line = '\t'.join([drug, gene] + [f"{v:.6f}" for v in vec]) + '\n'
        f.write(line)

log_print(f"✅ Second layer outputs saved to '{output_file}'")