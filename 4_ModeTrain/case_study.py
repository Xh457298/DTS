import os
import logging
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, \
    average_precision_score, roc_curve, precision_recall_curve, auc
from torch import optim
from torch_geometric.data import HeteroData
from torch_geometric.loader import LinkNeighborLoader
from torch_geometric.nn import HGTConv
from torch_geometric.transforms import RandomLinkSplit
import torch.nn as nn
from torch_geometric.utils import negative_sampling
from tqdm import tqdm
import torch.nn.init as init

# 创建日志和图像存储目录
log_dir = 'logs'
plot_dir = 'plots'
os.makedirs(log_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

# 设置日志系统
logging.basicConfig(
    filename=os.path.join(log_dir, 'training.log'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger()


# ----------------------------
# Step 1: 加载数据函数（增加药物、靶标映射）
# ----------------------------
def load_data():
    """
    加载数据集并进行预处理。
    返回：
        edges, disease_to_id, dt_features, dt_ids, dt_id_to_drug_target
    """
    logger.info("Loading data...")

    dt_df = pd.read_csv('filtered_DT_node_with_DT_node_front.tsv', sep='\t', low_memory=False)
    dt_df = dt_df.iloc[1:]  # 跳过标题行
    dt_features = {}
    dt_ids = []
    dt_id_to_drug_target = {}  # 新增：存储 dt_id -> (drug_name, target_name)

    for _, row in dt_df.iterrows():
        try:
            dt_id = int(row.iloc[0])
        except ValueError:
            continue

        # 第2列药物名称，第3列靶标名称
        drug_name = str(row.iloc[1]) if len(row) > 1 else "Unknown"
        target_name = str(row.iloc[2]) if len(row) > 2 else "Unknown"
        dt_id_to_drug_target[dt_id] = (drug_name, target_name)

        features = row.iloc[3:].astype(float).values
        dt_features[dt_id] = torch.tensor(features, dtype=torch.float)
        dt_ids.append(dt_id)

    edges = []
    diseases = set()
    with open('disease_DT_node_only.tsv', 'r') as f:
        reader = iter(f)
        next(reader)
        for line in reader:
            if not line.strip():
                continue
            parts = line.strip().split('\t')
            disease_name = parts[0]
            diseases.add(disease_name)
            try:
                dt_id = int(parts[1])
            except (ValueError, IndexError):
                continue
            edges.append((disease_name, dt_id))

    disease_to_id = {d: i for i, d in enumerate(sorted(diseases))}
    return edges, disease_to_id, dt_features, dt_ids, dt_id_to_drug_target


# ----------------------------
# Step 2: 构建异构图函数
# ----------------------------
def build_graph(edges, disease_to_id, dt_ids, dt_features):
    """
    根据加载的数据构建异构图。
    """
    logger.info("Building graph...")
    dt_id_list = sorted(set(dt_ids))
    dt_id_to_index = {dt_id: idx for idx, dt_id in enumerate(dt_id_list)}
    num_dt_nodes = len(dt_id_list)
    feature_dim = dt_features[dt_id_list[0]].shape[0]

    # 随机初始化疾病的特征
    num_disease_nodes = len(disease_to_id)
    disease_features = torch.empty((num_disease_nodes, feature_dim), dtype=torch.float)
    init.uniform_(disease_features, a=-0.1, b=0.1)

    x_dt = torch.zeros((num_dt_nodes, feature_dim), dtype=torch.float)
    for dt_id, feat in dt_features.items():
        if dt_id in dt_id_to_index:
            x_dt[dt_id_to_index[dt_id]] = feat

    data = HeteroData()
    data['disease'].x = disease_features
    data['DT_node'].x = x_dt

    edge_list = []
    for disease_name, dt_id in edges:
        if disease_name in disease_to_id:
            disease_idx = disease_to_id[disease_name]
            if dt_id in dt_id_to_index:
                dt_idx = dt_id_to_index[dt_id]
                edge_list.append([disease_idx, dt_idx])

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
    data['disease', 'related_to', 'DT_node'].edge_index = edge_index
    rev_edge_index = edge_index.flip([0])
    data['DT_node', 'rev_related_to', 'disease'].edge_index = rev_edge_index

    transform = RandomLinkSplit(
        edge_types=[('disease', 'related_to', 'DT_node')],
        num_val=0.1,
        num_test=0.1,
        is_undirected=False,
        add_negative_train_samples=False,
        neg_sampling_ratio=1.0,
    )
    train_data, val_data, test_data = transform(data)

    # 返回映射信息，用于后续案例研究
    return train_data, val_data, test_data, data, dt_id_list, dt_id_to_index


# ----------------------------
# Step 3: 定义模型结构
# ----------------------------
class GNN(torch.nn.Module):
    def __init__(self, hidden_dim, metadata):
        super(GNN, self).__init__()
        self.linear_dict = nn.ModuleDict({
            'disease': nn.Linear(64, 128),
            'DT_node': nn.Linear(64, 128),
        })
        self.conv1 = HGTConv(128, 32, metadata, heads=2)
        self.conv2 = HGTConv(32, hidden_dim, metadata)

    def forward(self, data):
        x_dict = {
            node_type: self.linear_dict[node_type](x)
            for node_type, x in data.x_dict.items()
        }
        edge_index_dict = data.edge_index_dict
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: F.leaky_relu(x) for key, x in x_dict.items()}
        x_dict = self.conv2(x_dict, edge_index_dict)
        return x_dict


class LinkPredictor(torch.nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.lin = torch.nn.Linear(hidden_dim * 2, 1)

    def forward(self, z_src, z_dst):
        return self.lin(torch.cat([z_src, z_dst], dim=-1)).squeeze(-1)


class Model(torch.nn.Module):
    def __init__(self, gnn, predictor):
        super().__init__()
        self.gnn = gnn
        self.predictor = predictor

    def forward(self, data, edge_label_index=None):
        z_dict = self.gnn(data)
        if edge_label_index is None:
            return z_dict
        src_type, rel_type, dst_type = ('disease', 'related_to', 'DT_node')
        src, dst = edge_label_index
        pred = self.predictor(z_dict[src_type][src], z_dict[dst_type][dst])
        return pred


# ----------------------------
# Step 4: 训练与评估函数
# ----------------------------
def train(model, train_loader, optimizer, device, epoch_desc="Training"):
    model.train()
    total_loss = 0
    preds_all = []
    labels_all = []

    for batch in tqdm(train_loader, desc=epoch_desc):
        optimizer.zero_grad()
        batch = batch.to(device)
        # 获取正边索引
        edge_label_index = batch['disease', 'related_to', 'DT_node'].edge_label_index

        # 生成负边
        neg_edge_index = negative_sampling(
            edge_index=edge_label_index,
            num_nodes=(batch['disease'].num_nodes, batch['DT_node'].num_nodes),
            num_neg_samples=edge_label_index.size(1)
        )

        # 合并正负边
        all_edge_index = torch.cat([edge_label_index, neg_edge_index], dim=-1)
        # 构建标签：正边为1，负边为0
        edge_label = torch.cat([
            torch.ones(edge_label_index.size(1)),
            torch.zeros(neg_edge_index.size(1))
        ], dim=0).to(device)

        out = model(batch, all_edge_index)
        loss = F.binary_cross_entropy_with_logits(out, edge_label.float())
        loss.backward()
        optimizer.step()

        probs = out.sigmoid().detach().cpu()
        preds_all.append(probs)
        labels_all.append(edge_label.cpu())
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    preds = torch.cat(preds_all)
    labels = torch.cat(labels_all)
    preds_binary = (preds.numpy() > 0.5).astype(int)

    acc = accuracy_score(labels, preds_binary)
    prec = precision_score(labels, preds_binary, zero_division=0)
    rec = recall_score(labels, preds_binary, zero_division=0)
    f1 = f1_score(labels, preds_binary, zero_division=0)
    auc = roc_auc_score(labels, preds)
    aupr = average_precision_score(labels, preds)

    metrics = {
        "loss": avg_loss,
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "aupr": aupr
    }
    return metrics


def evaluate_test(model, data_loader, device, desc="Evaluating", save_plot=False, epoch=0):
    model.eval()
    preds_all = []
    labels_all = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc=desc):
            batch = batch.to(device)
            edge_label_index = batch['disease', 'related_to', 'DT_node'].edge_label_index

            neg_edge_index = negative_sampling(
                edge_index=edge_label_index,
                num_nodes=(batch['disease'].num_nodes, batch['DT_node'].num_nodes),
                num_neg_samples=edge_label_index.size(1)
            )

            all_edge_index = torch.cat([edge_label_index, neg_edge_index], dim=-1)
            edge_label = torch.cat([
                torch.ones(edge_label_index.size(1)),
                torch.zeros(neg_edge_index.size(1))
            ], dim=0).to(device)

            out = model(batch, all_edge_index)
            probs = out.sigmoid().cpu()
            preds_all.append(probs)
            labels_all.append(edge_label.cpu())

    preds = torch.cat(preds_all)
    labels = torch.cat(labels_all)

    loss = torch.nn.functional.binary_cross_entropy(preds, labels.float()).item()
    preds_binary = (preds.numpy() > 0.5).astype(int)

    acc = accuracy_score(labels, preds_binary)
    prec = precision_score(labels, preds_binary, zero_division=0)
    rec = recall_score(labels, preds_binary, zero_division=0)
    f1 = f1_score(labels, preds_binary, zero_division=0)
    aucs = roc_auc_score(labels, preds)
    aupr = average_precision_score(labels, preds)

    metrics = {
        "loss": loss,
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": aucs,
        "aupr": aupr,
        "preds": preds,
        "labels": labels
    }

    if save_plot:
        fpr, tpr, _ = roc_curve(labels, preds)
        roc_auc = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label='ROC curve (area = %0.2f)' % roc_auc)
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - Epoch {epoch}')
        plt.legend(loc="lower right")
        plt.savefig(f"plots/roc_epoch_{epoch}.png")
        plt.close()

        precision, recall, _ = precision_recall_curve(labels, preds)
        avg_prec = average_precision_score(labels, preds)
        plt.figure()
        plt.plot(recall, precision, label='PR curve (AP = %0.2f)' % avg_prec)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - Epoch {epoch}')
        plt.legend(loc="lower left")
        plt.savefig(f"plots/pr_epoch_{epoch}.png")
        plt.close()
        print('AUC和AUPR图像保存完整, 在plots文件夹里面')

    return metrics


# ----------------------------
# Step 5: 案例研究：预测并排序
# ----------------------------
def predict_and_rank(model, loader, device, disease_idx_to_name, dt_idx_to_id):
    """
    对验证集所有正边和生成的负边进行预测，返回按分数降序排序的结果列表。
    """
    model.eval()
    results = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting and ranking"):
            batch = batch.to(device)
            edge_label_index = batch['disease', 'related_to', 'DT_node'].edge_label_index

            neg_edge_index = negative_sampling(
                edge_index=edge_label_index,
                num_nodes=(batch['disease'].num_nodes, batch['DT_node'].num_nodes),
                num_neg_samples=edge_label_index.size(1)
            )

            all_edge_index = torch.cat([edge_label_index, neg_edge_index], dim=-1)
            labels = torch.cat([
                torch.ones(edge_label_index.size(1)),
                torch.zeros(neg_edge_index.size(1))
            ], dim=0).to(device)

            out = model(batch, all_edge_index)
            scores = out.sigmoid().cpu().numpy()
            labels = labels.cpu().numpy()

            disease_indices = all_edge_index[0].cpu().numpy()
            dt_indices = all_edge_index[1].cpu().numpy()

            for i in range(len(scores)):
                results.append({
                    'disease_idx': disease_indices[i],
                    'dt_idx': dt_indices[i],
                    'label': labels[i],
                    'score': scores[i]
                })

    sorted_results = sorted(results, key=lambda x: x['score'], reverse=True)
    return sorted_results


# ----------------------------
# Step 6: 主函数
# ----------------------------
def main():
    print("【开始加载数据】")
    edges, disease_to_id, dt_features, dt_ids, dt_id_to_drug_target = load_data()  # 接收5个返回值
    train_data, val_data, test_data, data, dt_id_list, dt_id_to_index = build_graph(
        edges, disease_to_id, dt_ids, dt_features
    )

    # 构建反向映射：索引 -> 实体名称
    disease_idx_to_name = {idx: name for name, idx in disease_to_id.items()}
    dt_idx_to_id = {idx: dt_id for dt_id, idx in dt_id_to_index.items()}

    print(train_data)
    print(val_data)
    print(test_data)
    logger.info(train_data)
    logger.info(val_data)
    logger.info(test_data)

    # 创建数据加载器（指定 edge_label_index 为边类型）
    train_loader = LinkNeighborLoader(
        data=train_data,
        num_neighbors={
            ('disease', 'related_to', 'DT_node'): [10, 5],
            ('DT_node', 'rev_related_to', 'disease'): [10, 5],
        },
        batch_size=128,
        shuffle=True,
        edge_label_index=('disease', 'related_to', 'DT_node'),
    )

    val_loader = LinkNeighborLoader(
        data=val_data,
        num_neighbors={
            ('disease', 'related_to', 'DT_node'): [10, 5],
            ('DT_node', 'rev_related_to', 'disease'): [10, 5],
        },
        batch_size=128,
        shuffle=False,
        edge_label_index=('disease', 'related_to', 'DT_node'),
    )

    test_loader = LinkNeighborLoader(
        data=test_data,
        num_neighbors={
            ('disease', 'related_to', 'DT_node'): [10, 5],
            ('DT_node', 'rev_related_to', 'disease'): [10, 5],
        },
        batch_size=128,
        shuffle=False,
        edge_label_index=('disease', 'related_to', 'DT_node'),
    )
    print("✅ 数据加载完成")

    # 初始化模型
    print("【开始模型初始化】")
    hidden_dim = 64
    gnn = GNN(hidden_dim, data.metadata())
    predictor = LinkPredictor(hidden_dim)
    model = Model(gnn, predictor)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print("✅ 模型初始化完成")

    print("【开始模型训练】")
    best_val_loss = float('inf')
    epochs = 3

    for epoch in range(epochs):
        # 训练
        train_metrics = train(model, train_loader, optimizer, device, f"Epoch {epoch + 1} Training")
        train_msg = (f"Epoch {epoch + 1}: Train Loss={train_metrics['loss']:.4f}, ACC={train_metrics['acc']:.4f}, "
                     f"Precision={train_metrics['precision']:.4f}, Recall={train_metrics['recall']:.4f}, "
                     f"F1={train_metrics['f1']:.4f}, AUC={train_metrics['auc']:.4f}, AUPR={train_metrics['aupr']:.4f}")
        print(train_msg)
        logger.info(train_msg)

        # 验证
        val_metrics = evaluate_test(model, val_loader, device, "Validation")
        val_msg = (f"Epoch {epoch + 1}: Val Loss={val_metrics['loss']:.4f}, ACC={val_metrics['acc']:.4f}, "
                   f"Precision={val_metrics['precision']:.4f}, Recall={val_metrics['recall']:.4f}, "
                   f"F1={val_metrics['f1']:.4f}, AUC={val_metrics['auc']:.4f}, AUPR={val_metrics['aupr']:.4f}")
        print(val_msg)
        logger.info(val_msg)

        # 模型保存
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save(model.state_dict(), 'case_study.pth')
            msg = f"Epoch {epoch + 1} - 最佳模型已保存至 case_study.pth"
            print(msg)
            logger.info(msg)

            # 测试并画图
            model.load_state_dict(torch.load('case_study.pth'))
            test_metrics = evaluate_test(model, test_loader, device, "Testing", save_plot=True, epoch=epoch + 1)
            test_msg = (f"Test Results after Epoch {epoch + 1}:\n"
                        f"ACC={test_metrics['acc']:.4f}, Precision={test_metrics['precision']:.4f}, "
                        f"Recall={test_metrics['recall']:.4f}, F1={test_metrics['f1']:.4f}, "
                        f"AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}")
            print(test_msg)
            logger.info(test_msg)

    # ========== 案例研究：预测验证集并输出 top-K 候选 ==========
    print("【开始案例研究】")
    model.load_state_dict(torch.load('case_study.pth'))
    print("Loaded best model for prediction.")

    # 使用验证集加载器进行排序
    sorted_results = predict_and_rank(model, val_loader, device, disease_idx_to_name, dt_idx_to_id)

    top_k = 100
    candidates = []
    for i, res in enumerate(sorted_results[:top_k]):
        disease_name = disease_idx_to_name[res['disease_idx']]
        dt_id = dt_idx_to_id[res['dt_idx']]
        drug_name, target_name = dt_id_to_drug_target.get(dt_id, ("Unknown", "Unknown"))
        candidates.append({
            'rank': i + 1,
            'disease': disease_name,
            'drug_name': drug_name,      # 新增
            'target_name': target_name,  # 新增
            'DT_node': dt_id,            # 保留原始编号，便于追溯
            'true_label': res['label'],
            'pred_score': res['score']
        })

    df = pd.DataFrame(candidates)
    df.to_csv(f'candidates_top{top_k}.csv', index=False)
    print(f"Top {top_k} candidates saved to candidates_top{top_k}.csv")

    print("Training finished.")


if __name__ == "__main__":
    main()