"""本机合理自测：只使用 label_mask 为真的 1624 个有标签节点，从中再切 train/val。

模板的 60/20/20 划分把 val/test 落在无标签占位节点上，本地指标无意义；
本脚本不依赖 dataset.py / sklearn，直接读 cora.npz，用于验证 S1/S2/S3 实现是否正确。
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NPZ = Path(__file__).resolve().parent / "data" / "Cora" / "cora.npz"


class GraphConvolution(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        support = torch.mm(x, self.weight)
        output = torch.mm(adj, support)
        return output + self.bias


class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.gc1 = GraphConvolution(input_dim, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, output_dim)

    def forward(self, x, adj):
        x = self.gc1(x, adj)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.gc2(x, adj)
        return x


@torch.no_grad()
def accuracy(model, x, adj, y, mask):
    model.eval()
    pred = model(x, adj).argmax(1)
    return (pred[mask] == y[mask]).float().mean().item()


def main():
    torch.manual_seed(42)
    d = np.load(NPZ, allow_pickle=False)
    x = torch.from_numpy(d["x"]).float()
    adj = torch.from_numpy(d["adj"]).float()
    y = torch.from_numpy(d["y"]).long()
    lm = torch.from_numpy(d["label_mask"]).bool()

    labeled = lm.nonzero(as_tuple=True)[0]
    perm = labeled[torch.randperm(labeled.numel())]
    n_val = int(round(labeled.numel() * 0.2))
    tr = torch.zeros(2708, dtype=torch.bool)
    va = torch.zeros(2708, dtype=torch.bool)
    tr[perm[n_val:]] = True          # 1299 个有标签节点训练
    va[perm[:n_val]] = True          # 325 个有标签节点留出验证
    print(f"有标签节点: {int(lm.sum())}  ->  train={int(tr.sum())} val={int(va.sum())}")

    model = GCN(x.shape[1], 16, 7)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    for epoch in range(1, 201):
        model.train()
        opt.zero_grad()
        out = model(x, adj)
        loss = F.cross_entropy(out[tr], y[tr])
        loss.backward()
        opt.step()
        if epoch % 20 == 0:
            print(f"epoch {epoch:3d} | loss {loss.item():.4f} | "
                  f"val acc {accuracy(model, x, adj, y, va):.4f} | "
                  f"train acc {accuracy(model, x, adj, y, tr):.4f}")

    print("\n最终: train acc %.4f  val acc %.4f"
          % (accuracy(model, x, adj, y, tr), accuracy(model, x, adj, y, va)))

    # 全图预测分布，检查是否塌缩到单一类别
    model.eval()
    with torch.no_grad():
        pred = model(x, adj).argmax(1)
    print("全图预测类别分布:", torch.bincount(pred, minlength=7).tolist())
    print("（若全图预测分布与训练标签分布同量级，说明模型没有塌缩；"
          "之前 0.1013 的 test acc 是因为 test 节点标签是占位 0）")


if __name__ == "__main__":
    main()
