import pandas as pd
import numpy as np
import networkx as nx
from gensim.models.callbacks import CallbackAny2Vec
from node2vec import Node2Vec
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc, \
    precision_recall_curve
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from gensim.models import Word2Vec


# ====================== Step 0: 工具函数 - 记录日志 ======================
def log_print(msg, log_file="train_log.txt"):
    print(msg)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ====================== Step 1: 加载原始数据 ======================
log_print("Loading data...")
df = pd.read_csv('ChG-Miner_miner-chem-gene.tsv', sep='\t', header=None, names=['#Drug', 'Gene'])
log_print(f"Total interactions: {len(df)}")

df['Drug'] = 'D_' + df['#Drug']
df['Gene'] = 'G_' + df['Gene']


# ====================== Step 2: 构建交互图 ======================
log_print("Building interaction graph...")
G = nx.Graph()

for _, row in df.iterrows():
    drug = row['Drug']
    gene = row['Gene']
    G.add_edge(drug, gene)


# ====================== Step 3_T_S: 使用 Node2Vec 学习节点嵌入 ======================
log_print("Learning embeddings using Node2Vec...")

NODE2VEC_MODEL_PATH = "node2vec_model.bin"

if os.path.exists(NODE2VEC_MODEL_PATH):
    log_print("Loading pre-trained Node2Vec model...")
    model = Word2Vec.load(NODE2VEC_MODEL_PATH)
else:
    log_print("Training Node2Vec model...")
    node2vec = Node2Vec(G, dimensions=128, walk_length=30, num_walks=200, workers=4)

    class TqdmCallback(CallbackAny2Vec):
        def __init__(self, epochs):
            self.pbar = None
            self.epochs = epochs

        def on_train_begin(self, model):
            self.pbar = tqdm(total=self.epochs, desc="Training Node2Vec (速度较慢)")

        def on_epoch_end(self, model):
            self.pbar.update(1)

        def on_train_end(self, model):
            self.pbar.close()

    model = node2vec.fit(window=10,
                         min_count=1,
                         batch_words=4,
                         epochs=10,
                         callbacks=[TqdmCallback(epochs=10)])

    model.save(NODE2VEC_MODEL_PATH)

embedding_dict = {node: model.wv[node] for node in model.wv.index_to_key}


# ====================== Step 4: 构造正样本和负样本 ======================
log_print("Generating positive and negative samples...")

positive_pairs = list(zip(df['Drug'], df['Gene']))
labels = [1] * len(positive_pairs)

drug_nodes = [n for n in G.nodes if n.startswith('D_')]
gene_nodes = [n for n in G.nodes if n.startswith('G_')]

negative_pairs = []
existing_edges = set(G.edges())

pbar = tqdm(total=len(positive_pairs), desc="Generating negatives")
while len(negative_pairs) < len(positive_pairs):
    drug = np.random.choice(drug_nodes)
    gene = np.random.choice(gene_nodes)
    if (drug, gene) not in existing_edges:
        negative_pairs.append((drug, gene))
        pbar.update(1)
pbar.close()

all_pairs = positive_pairs + negative_pairs
all_labels = [1]*len(positive_pairs) + [0]*len(negative_pairs)


# ====================== Step 5: 构造输入特征 ======================
def get_pair_embedding(drug, gene):
    return np.concatenate([embedding_dict[drug], embedding_dict[gene]])

X = np.array([get_pair_embedding(d, g) for d, g in all_pairs])
y = np.array(all_labels)


# ====================== Step 6: 划分训练/验证/测试集 ======================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42)


# ====================== Step 7: 构建 PyTorch Dataset 和 DataLoader ======================
class InteractionDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return torch.tensor(self.features[idx], dtype=torch.float32), \
               torch.tensor(self.labels[idx], dtype=torch.float32)

train_dataset = InteractionDataset(X_train, y_train)
val_dataset = InteractionDataset(X_val, y_val)
test_dataset = InteractionDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64)
test_loader = DataLoader(test_dataset, batch_size=64)


# ====================== Step 8: 定义分类模型（MLP） ======================
class MLPClassifier(nn.Module):
    def __init__(self, input_dim):
        super(MLPClassifier, self).__init__()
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


# ====================== Step 9: 初始化模型 & 设备 ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_dim = X_train.shape[1]
model = MLPClassifier(input_dim).to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

os.makedirs("./best_model", exist_ok=True)
best_val_auc = 0.0


# ====================== Step 10: 训练循环（带完整指标输出）======================
for epoch in range(50):
    model.train()
    total_loss = 0

    train_true, train_probs = [], []

    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # 收集预测结果
        train_true.extend(y_batch.cpu().numpy())
        train_probs.extend(outputs.detach().cpu().numpy())

    # 计算 Train Metrics
    train_preds = (np.array(train_probs) > 0.5).astype(int)
    train_auc = roc_auc_score(train_true, train_probs)
    train_acc = accuracy_score(train_true, train_preds)
    train_f1 = f1_score(train_true, train_preds)
    train_prec = precision_score(train_true, train_preds)
    train_rec = recall_score(train_true, train_preds)

    # 验证集评估
    model.eval()
    val_true, val_probs = [], []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.cpu().numpy()
            probs = model(X_batch).cpu().numpy()
            preds = (probs > 0.5).astype(int)

            val_true.extend(y_batch)
            val_probs.extend(probs)

    val_auc = roc_auc_score(val_true, val_probs)
    val_preds = (np.array(val_probs) > 0.5).astype(int)
    val_acc = accuracy_score(val_true, val_preds)
    val_f1 = f1_score(val_true, val_preds)
    val_prec = precision_score(val_true, val_preds)
    val_rec = recall_score(val_true, val_preds)

    msg = f"\nEpoch {epoch+1} | Loss: {total_loss:.4f}"
    msg += f"\nTrain: AUC={train_auc:.4f}, ACC={train_acc:.4f}, F1={train_f1:.4f}, Prec={train_prec:.4f}, Rec={train_rec:.4f}"
    msg += f"\nVal:   AUC={val_auc:.4f}, ACC={val_acc:.4f}, F1={val_f1:.4f}, Prec={val_prec:.4f}, Rec={val_rec:.4f}"
    log_print(msg)

    # 保存最佳模型
    if val_auc > best_val_auc:
        best_val_auc = val_auc
        save_path = "./best_model/best_model_by_AUC.pth"
        torch.save(model.state_dict(), save_path)
        log_print(f"✅ Saved new best model to {save_path}")


# ====================== Step 11: 测试集最终评估 ======================
log_print("\nTesting the best model...")
model.load_state_dict(torch.load("./best_model/best_model_by_AUC.pth"))
model.eval()

test_true, test_probs = [], []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.cpu().numpy()
        probs = model(X_batch).cpu().numpy()

        test_true.extend(y_batch)
        test_probs.extend(probs)

test_preds = (np.array(test_probs) > 0.5).astype(int)
test_auc = roc_auc_score(test_true, test_probs)
test_acc = accuracy_score(test_true, test_preds)
test_f1 = f1_score(test_true, test_preds)
test_prec = precision_score(test_true, test_preds)
test_rec = recall_score(test_true, test_preds)

msg = "\nTest Results:"
msg += f"\nAUC: {test_auc:.4f}"
msg += f"\nAccuracy: {test_acc:.4f}"
msg += f"\nF1 Score: {test_f1:.4f}"
msg += f"\nPrecision: {test_prec:.4f}"
msg += f"\nRecall: {test_rec:.4f}"
log_print(msg)


# ====================== Step 12: 绘制 ROC 曲线 ======================
fpr, tpr, _ = roc_curve(test_true, test_probs)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.show()

# ====================== 新增：Step 13: 绘制 PR 曲线（AUPR）======================
precision, recall, _ = precision_recall_curve(test_true, test_probs)
aupr = auc(recall, precision)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUPR = {aupr:.2f})')
plt.plot([0, 1], [sum(test_true)/len(test_true), sum(test_true)/len(test_true)],
         color='red', linestyle='--', lw=2, label='No-skill classifier')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend(loc="upper right")
plt.show()