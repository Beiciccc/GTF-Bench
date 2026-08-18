"""
基线模型：图传播岭回归 ranker（numpy/sklearn，默认）+ 无图基线（用于 G3 图可测性）。
可选 torch 2-layer GCN（仅用于 GPU 微基准 / 真实数据，guarded import）。

图如何进入预测：对每期特征 X[t]∈R^{N×F} 做一跳传播 Z[t]=Â[t]·X[t]，
拼接 [X, Z] 作为岭回归输入。若 final 图编码了未来聚类（泄漏），Z_final 即把未来
结构带进预测 → 测试期 IC 升高 → ΔL2_solo>0。这是单因子切换可检出的机制。
"""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from graph import normalize_adj


def design_matrix(features_t: np.ndarray, adj_t: np.ndarray | None) -> np.ndarray:
    """构造单期设计矩阵：use_graph 时拼接一跳传播特征。adj_t=None 即无图基线。"""
    X = features_t                                  # [N, F]
    if adj_t is None:
        return X
    Z = normalize_adj(adj_t) @ X                    # [N, F]
    return np.hstack([X, Z])                         # [N, 2F]


def walk_forward_ic(
    panel,
    adj_for_period,                                  # callable(t)->[N,N] 或 None（无图）
    train_window: int = 24,
    top_frac: float = 0.1,
    ridge_alpha: float = 1.0,
    nan_policy: str = "zero",        # "zero": 常数预测的未定义 rank-IC 置 0;"drop": pairwise 删除该期
):
    """
    严格 walk-forward：在 [t-W, t-1] 上拟合岭回归，预测第 t 期截面分数，
    与 labels[t]（未来收益）算截面 rank-IC，并构造 top/bottom 分位多空组合收益。
    返回 ic_series, ls_series（均为长度 = 测试期数 的 np.ndarray）。
    """
    from scipy.stats import spearmanr
    T = panel.features.shape[0]
    ic_list, ls_list = [], []
    test_periods = range(train_window, T - 1)        # 需 labels[t] 存在（t<=T-2）
    for t in test_periods:
        Xtr, ytr = [], []
        for s in range(t - train_window, t):
            y = panel.labels[s]
            mask = np.isfinite(y)                        # 按期掩码有效股票（剔除 NaN/inf）
            if mask.sum() < 10:
                continue
            D = design_matrix(panel.features[s], adj_for_period(s))
            Xtr.append(D[mask]); ytr.append(y[mask])
        if not Xtr:
            continue
        Xtr = np.vstack(Xtr)
        ytr = np.concatenate(ytr)
        scaler = StandardScaler().fit(Xtr)
        model = Ridge(alpha=ridge_alpha).fit(scaler.transform(Xtr), ytr)

        Xte = design_matrix(panel.features[t], adj_for_period(t))
        pred = model.predict(scaler.transform(Xte))
        realized = panel.labels[t]
        m = np.isfinite(realized)
        if m.sum() < 10:
            continue
        pred_m, real_m = pred[m], realized[m]
        ic, _ = spearmanr(pred_m, real_m)
        if np.isnan(ic):
            if nan_policy == "drop":
                continue                                 # pairwise deletion：剔除常数预测期，不置 0
            ic = 0.0
        ic_list.append(ic)

        k = max(1, int(round(top_frac * len(pred_m))))
        order = np.argsort(pred_m)
        ls_list.append(real_m[order[-k:]].mean() - real_m[order[:k]].mean())

    return np.array(ic_list), np.array(ls_list)


# ----------------- 真实 RSR 复现（Relational Stock Ranking, Feng et al. TOIS'19） -----------------
# 机制：GRU 编码每股价格序列 → 与当期因子拼接得 embedding e_i；关系图卷积 a=Â·e 在关系图上
# 传播；head([e,a]) 出排序分数；损失 = 回归(MSE) + pairwise ranking（RSR 原文的联合损失）。
# 这是真实序列+关系图+排序模型，替代占位的图传播岭回归。
class RSRModel:
    """惰性构造的 torch 模块包装（torch 为可选依赖）。
    tgc=False: 固定 1-hop 图卷积 Â·e（RSR-lite）。
    tgc=True : RSR 的 TGC 关系层 = masked graph attention（学习型关系聚合，更激进地用图）。"""
    def __init__(self, n_feat, hidden=16, seed=0, tgc=False, read_weights=False):
        import torch, torch.nn as nn
        torch.manual_seed(seed)
        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(input_size=1, hidden_size=hidden, batch_first=True)
                self.proj = nn.Linear(hidden + n_feat, hidden)
                self.tgc = tgc
                self.read_weights = read_weights
                if tgc:
                    self.Wv = nn.Linear(hidden, hidden, bias=False)
                    self.a1 = nn.Linear(hidden, 1, bias=False)
                    self.a2 = nn.Linear(hidden, 1, bias=False)
                    self.leaky = nn.LeakyReLU(0.2)
                    if read_weights:
                        self.aw = nn.Parameter(torch.tensor(1.0))     # 让边权进入 attention 打分
                self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            def forward(self, seq, feat, graph):
                _, hn = self.gru(seq)                 # hn [1,N,hidden]
                e = torch.relu(self.proj(torch.cat([hn[-1], feat], dim=1)))  # [N,hidden]
                if graph is None:
                    rel = e
                elif self.tgc:                        # TGC：在关系图上做 masked graph attention
                    S = self.leaky(self.a1(e) + self.a2(e).t())            # [N,N] 注意力打分（节点项）
                    if self.read_weights:                                  # 读边权变体：标准化 log 边权进打分
                        Wlog = torch.log1p(graph)
                        m = graph > 0
                        if bool(m.any()):
                            mu = Wlog[m].mean(); sd = Wlog[m].std() + 1e-6
                            S = S + self.aw * torch.where(m, (Wlog - mu) / sd, torch.zeros_like(Wlog))
                    S = S.masked_fill(graph <= 0, float("-inf"))           # 只在共持图边上聚合
                    alpha = torch.nan_to_num(torch.softmax(S, dim=1))      # 邻居归一化（孤立点→0）
                    rel = alpha @ self.Wv(e)                               # [N,hidden] 学习型关系聚合
                else:
                    rel = graph @ e                   # 固定 1-hop 图卷积
                return self.head(torch.cat([e, rel], dim=1)).squeeze(-1)   # [N]
        self.net = _Net()


def rsr_walk_forward(panel, adj_for_period, train_window=24, top_frac=0.1, seq_len=12,
                     hidden=16, epochs=40, lr=1e-2, rank_w=1.0, seed=0, device="cpu", tgc=False,
                     read_weights=False):
    """RSR 的 walk-forward：在训练窗上训练一次（序列+图+排序损失），在测试段逐期出 rank-IC/多空。
    返回 (ic_series, ls_series)，与 walk_forward_ic 接口一致，可直接喂给 ΔL2 机器。"""
    import torch
    from scipy.stats import spearmanr
    dev = torch.device(device)
    T, N, F = panel.features.shape
    R = panel.returns
    seq_len = min(seq_len, train_window)

    def seq_at(s):
        w = R[s - seq_len:s]                                   # [seq_len, N]
        w = np.where(np.isfinite(w), w, 0.0)                   # NaN/inf → 0
        return torch.tensor(w.T[:, :, None], dtype=torch.float32, device=dev)

    def feat_at(s):
        return torch.tensor(panel.features[s], dtype=torch.float32, device=dev)

    def ahat_at(s):
        A = adj_for_period(s)
        if A is None:
            return None
        # TGC 用原始邻接做注意力 mask；1-hop 用对称归一化邻接
        return torch.tensor(A if tgc else normalize_adj(A), dtype=torch.float32, device=dev)

    model = RSRModel(n_feat=F, hidden=hidden, seed=seed, tgc=tgc, read_weights=read_weights).net.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # 按期掩码：保留有效股票数≥10 的期（真实数据每期部分缺失）
    train_periods = [s for s in range(seq_len, train_window)
                     if np.isfinite(panel.labels[s]).sum() >= 10]
    if not train_periods:
        return np.array([]), np.array([])

    for _ in range(epochs):
        model.train(); opt.zero_grad(); loss = 0.0
        for s in train_periods:
            pred = model(seq_at(s), feat_at(s), ahat_at(s))
            yv = panel.labels[s]
            fin = np.isfinite(yv)
            midx = torch.tensor(np.where(fin)[0], device=dev)
            p = pred[midx]
            y = torch.tensor(yv[fin], dtype=torch.float32, device=dev)
            y = (y - y.mean()) / (y.std() + 1e-6)
            mse = ((p - y) ** 2).mean()
            di = p[:, None] - p[None, :]
            dy = torch.sign(y[:, None] - y[None, :])
            rank = torch.relu(-di * dy).mean()                 # pairwise ranking
            loss = loss + mse + rank_w * rank
        (loss / len(train_periods)).backward(); opt.step()

    model.eval(); ic, ls = [], []
    with torch.no_grad():
        for t in range(train_window, T - 1):
            pred = model(seq_at(t), feat_at(t), ahat_at(t)).cpu().numpy()
            realized = panel.labels[t]
            m = np.isfinite(realized)
            if m.sum() < 10:
                continue
            pred_m, real_m = pred[m], realized[m]
            c, _ = spearmanr(pred_m, real_m)
            ic.append(0.0 if np.isnan(c) else float(c))
            k = max(1, int(round(top_frac * len(pred_m)))); order = np.argsort(pred_m)
            ls.append(float(real_m[order[-k:]].mean() - real_m[order[:k]].mean()))
    return np.array(ic), np.array(ls)


# ----------------- 可选 torch GCN（仅 GPU 微基准 / 真实数据使用） -----------------
def torch_gcn_microbench(n_stocks: int = 1000, n_feat: int = 16, hidden: int = 64,
                         n_periods: int = 72, device: str | None = None):
    """跑一次 2-layer GCN 的前向+反向并计时，用于按实测校准 GPU-h 预算（计划 §5/§6）。"""
    import time
    import torch
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    A = torch.rand(n_stocks, n_stocks, device=dev)
    A = (A + A.t()) / 2
    d = A.sum(1).clamp_min(1e-6).pow(-0.5)
    Ahat = (A * d[:, None]) * d[None, :]
    X = torch.randn(n_stocks, n_feat, device=dev)
    W1 = torch.randn(n_feat, hidden, device=dev, requires_grad=True)
    W2 = torch.randn(hidden, 1, device=dev, requires_grad=True)
    y = torch.randn(n_stocks, 1, device=dev)
    t0 = time.time()
    for _ in range(n_periods):                       # 模拟 walk-forward 每期一次
        h = torch.relu(Ahat @ (X @ W1))
        out = Ahat @ (h @ W2)
        loss = ((out - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            W1 -= 1e-3 * W1.grad; W2 -= 1e-3 * W2.grad
            W1.grad = None; W2.grad = None
    dt = time.time() - t0
    return dict(device=str(dev), seconds_per_run=dt / n_periods,
                est_hours_one_method_8corners_5seeds=dt / n_periods * n_periods * 8 * 5 / 3600)
