"""Иерархия рядов, согласование прогнозов и оценка по уровням (ДЗ 3)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import ts_tools as T
import forecast_tools as F

METHODS = ["base", "BU", "TD", "OLS", "WLS", "MinT"]
METHOD_COLORS = {"base": "gray", "BU": "tab:olive", "TD": "tab:purple",
                 "OLS": "tab:blue", "WLS": "tab:green", "MinT": "tab:red"}
LEVEL_NAMES = {0: "всего", 1: "регионы", 2: "страны"}

# страны Европы в датасете, остальные (кроме UK) идут в «Rest of world»
EUROPE = {"Austria", "Belgium", "Channel Islands", "Cyprus", "Czech Republic", "Denmark",
          "EIRE", "European Community", "Finland", "France", "Germany", "Greece", "Iceland",
          "Italy", "Lithuania", "Malta", "Netherlands", "Norway", "Poland", "Portugal",
          "Spain", "Sweden", "Switzerland"}


# ------------------------------------------------------------------ данные и дерево
def select_sales(df):
    """Настоящие продажи товаров: без возвратов, без Quantity <= 0 и без служебных
    позиций (почта, комиссии и т.п.): у товаров код начинается с пяти цифр."""
    ok = (~df["InvoiceNo"].str.startswith("C") & (df["Quantity"] > 0)
          & df["StockCode"].str.match(r"^\d{5}"))
    return df.loc[ok].copy()


def week_index(df, sales):
    """Недели (воскресенье в конце), целиком покрытые данными, как в ДЗ 1."""
    s = sales.set_index("InvoiceDate")["Quantity"].resample("W").sum(min_count=1)
    s = T.drop_partial_edges(s, df["InvoiceDate"].min(), df["InvoiceDate"].max(), "W-SUN")
    return s.index


def make_groups(sales, cutoff, n_europe=4, n_world=1):
    """Какие страны остаются отдельными узлами, определяется по продажам до cutoff
    (до начала теста), так что будущее при выборе структуры не используется.
    Возвращает словарь страна -> нижний узел и словарь родитель -> дети."""
    train = sales[sales["InvoiceDate"] < cutoff]
    by_country = train.groupby("Country")["Quantity"].sum().sort_values(ascending=False)
    top_eu = [c for c in by_country.index if c in EUROPE][:n_europe]
    top_w = [c for c in by_country.index if c not in EUROPE and c != "United Kingdom"][:n_world]
    leaf = {}
    for c in sales["Country"].unique():
        if c == "United Kingdom":
            leaf[c] = c
        elif c in EUROPE:
            leaf[c] = c if c in top_eu else "Other Europe"
        else:
            leaf[c] = c if c in top_w else "Other world"
    children = {"Total": ["United Kingdom", "Europe", "Rest of world"],
                "Europe": top_eu + ["Other Europe"],
                "Rest of world": top_w + ["Other world"]}
    return leaf, children


class Hierarchy:
    """Дерево рядов. Узлы идут сверху вниз, нижний уровень в конце (как в лекции:
    y = S b, где b - нижние ряды)."""

    def __init__(self, children, root="Total"):
        self.root, self.children = root, children
        self.depth, self.parent = {root: 0}, {root: None}
        order = [root]
        for n in order:                              # обход в ширину
            for c in children.get(n, []):
                self.depth[c], self.parent[c] = self.depth[n] + 1, n
                order.append(c)
        self.agg = [n for n in order if n in children]
        self.bottom = [n for n in order if n not in children]
        self.nodes = self.agg + self.bottom
        self.S = np.array([[b in self.leaves(n) for b in self.bottom] for n in self.nodes],
                          dtype=float)

    def leaves(self, node):
        """Нижние узлы, из которых складывается node."""
        kids = self.children.get(node)
        if not kids:
            return [node]
        return [b for k in kids for b in self.leaves(k)]

    def level(self, node):
        return LEVEL_NAMES[self.depth[node]]

    def aggregate(self, bottom_df):
        """Все узлы по нижним рядам: суммируем детей в родителей."""
        vals = bottom_df[self.bottom].to_numpy() @ self.S.T
        return pd.DataFrame(vals, index=bottom_df.index, columns=self.nodes)

    def gaps(self, all_df):
        """Родитель минус сумма детей, по каждому родительскому узлу."""
        out = {p: all_df[p] - all_df[kids].sum(axis=1) for p, kids in self.children.items()}
        return pd.DataFrame(out)


def node_shares(hier, by_leaf):
    """Доля каждого узла в продажах, в процентах. by_leaf: продажи по нижним узлам."""
    total = by_leaf.sum()
    return {n: 100 * by_leaf.reindex(hier.leaves(n)).fillna(0).sum() / total for n in hier.nodes}


def weekly_bottom(sales, leaf_of_country, index, open_days, bottom):
    """Недельные ряды нижнего уровня. Пустая неделя при работающем магазине это
    ноль, неделя без торговли (рождественский перерыв) интерполируется. Все узлы
    считаются по нижним рядам, поэтому суммирование выполняется точно."""
    sales = sales.assign(node=sales["Country"].map(leaf_of_country))
    cols = {}
    for node in bottom:
        s = (sales[sales["node"] == node].set_index("InvoiceDate")["Quantity"]
             .resample("W").sum(min_count=1).reindex(index))
        s = T.fill_zero_if_open(s, open_days, "W-SUN")
        cols[node] = T.fill_missing(s, "interpolate") if s.isna().any() else s
    return pd.DataFrame(cols)


# ------------------------------------------------------------------ согласование
def shrink_cov(E):
    """Ковариация ошибок со сжатием к диагонали (Шефер-Штрим, как в MinT-shrink).
    E: ошибки прогноза на шаг вперёд, строки - моменты времени, столбцы - узлы."""
    t, n = E.shape
    S0 = E.T @ E / t
    sd = np.sqrt(np.diag(S0))
    sd[sd == 0] = 1.0
    Z = E / sd
    R = Z.T @ Z / t
    prod = Z[:, :, None] * Z[:, None, :]
    var_r = t / (t - 1) ** 3 * ((prod - prod.mean(0)) ** 2).sum(0)
    off = ~np.eye(n, dtype=bool)
    denom = (R[off] ** 2).sum()
    lam = float(np.clip(var_r[off].sum() / denom, 0, 1)) if denom > 0 else 1.0
    W = lam * np.diag(np.diag(S0)) + (1 - lam) * S0
    return W + 1e-8 * np.trace(W) / n * np.eye(n), lam


def error_weights(E, kind):
    """Матрица W для WLS (только дисперсии) и MinT (сжатая ковариация)."""
    if kind == "WLS":
        v = (E ** 2).mean(axis=0)
        v[v <= 0] = v[v > 0].mean() if (v > 0).any() else 1.0
        return np.diag(v), None
    return shrink_cov(E)


def reconcile(Y, S, method, W=None, p=None, nonneg=True):
    """Согласует прогнозы. Y: (k, n) независимые прогнозы по всем узлам, в порядке
    узлов иерархии. Возвращает согласованные прогнозы (k, n) и число обрезанных
    отрицательных значений.

    BU: берём прогнозы нижнего уровня. TD: делим прогноз «Total» по долям p.
    OLS, WLS, MinT: b = (S' W^-1 S)^-1 S' W^-1 y, для OLS W = I.
    """
    n, m = S.shape
    if method == "BU":
        b = Y[:, n - m:]
    elif method == "TD":
        b = Y[:, [0]] * p
    else:
        Wi = np.eye(n) if method == "OLS" else np.linalg.inv(W)
        G = np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)
        b = Y @ G.T
    clipped = int((b < 0).sum())
    if nonneg:
        b = np.maximum(b, 0.0)          # родителей потом пересчитаем суммой, согласованность сохраняется
    return b @ S.T, clipped


# ------------------------------------------------------------------ прогнозы по узлам
def base_forecasts(all_df, models_by_node, key="W"):
    """Базовые прогнозы моделей из ДЗ 2 для каждого узла, одна и та же схема
    скользящей проверки и одни и те же цели."""
    parts = []
    for node in all_df.columns:
        for m in models_by_node[node]:
            fc = F.rolling_backtest(m, all_df[node], key)
            fc["node"] = node
            parts.append(fc)
    return pd.concat(parts, ignore_index=True)


def to_wide(fc, nodes, value="y_pred"):
    w = fc.pivot_table(index=["model", "horizon", "origin", "target"], columns="node",
                       values=value, observed=True)
    return w[nodes]


def one_step_errors(models, all_df, first, start=12):
    """Ошибки прогноза на шаг вперёд на обучающей части (до первого прогноза
    теста), по ним оцениваются веса W. models: {узел: модель}."""
    rows = []
    for t in range(start, first):
        rows.append([all_df[node].iloc[t + 1]
                     - F.forecast_at(models[node], all_df[node].iloc[:first + 1], t, [1])[1]
                     for node in all_df.columns])
    return np.array(rows)


def historical_shares(all_df, hier, origins):
    """Средние исторические доли нижних рядов в «Total» по данным до каждого
    прогноза включительно: p_i = sum_t y_i / sum_t y_total (лекция, Top-Down)."""
    pos = all_df.index.get_indexer(origins)
    cum_b = all_df[hier.bottom].cumsum().to_numpy()
    cum_t = all_df[hier.root].cumsum().to_numpy()
    return cum_b[pos] / cum_t[pos][:, None]


def reconcile_all(fc, hier, all_df, weights, methods=METHODS):
    """Применяет все методы к базовым прогнозам каждой модели.
    weights: {модель: {"WLS": W, "MinT": W}}. Возвращает таблицу в длинном виде
    (метод 'base' это исходные прогнозы) и число обрезанных значений."""
    parts, clipped = [], {}
    for model, g in fc.groupby("model", observed=True):
        yhat = to_wide(g, hier.nodes)
        ytrue = to_wide(g, hier.nodes, "y_true")
        origins = yhat.index.get_level_values("origin")
        shares = historical_shares(all_df, hier, origins)
        for method in methods:
            if method == "base":
                out = yhat.to_numpy()
            else:
                out, n_clip = reconcile(yhat.to_numpy(), hier.S, method,
                                        W=weights[model].get(method), p=shares)
                clipped[(model, method)] = n_clip
            res = pd.DataFrame(out, index=yhat.index, columns=hier.nodes)
            ids = ["model", "horizon", "origin", "target"]
            long = res.reset_index().melt(id_vars=ids, var_name="node", value_name="y_pred")
            long["y_true"] = ytrue.reset_index().melt(id_vars=ids, var_name="node",
                                                      value_name="y_true")["y_true"].to_numpy()
            long["method"] = method
            parts.append(long)
    return pd.concat(parts, ignore_index=True), clipped


# ------------------------------------------------------------------ оценка
def node_metrics(long, scales):
    """Метрики по каждой связке модель, метод, горизонт, узел."""
    rows = []
    for (model, method, h, node), g in long.groupby(["model", "method", "horizon", "node"],
                                                    observed=True):
        m = F.compute_metrics(g["y_true"], g["y_pred"], scales[node])
        m["AE"] = float(np.abs(g["y_true"] - g["y_pred"]).sum())
        m["AY"] = float(g["y_true"].abs().sum())
        rows.append(dict(model=model, method=method, horizon=h, node=node, **m))
    return pd.DataFrame(rows)


def level_table(metrics, hier):
    """Средний MASE по узлам уровня и WAPE по сумме ошибок уровня."""
    m = metrics.copy()
    m["level"] = m["node"].map(hier.level)
    out = (m.groupby(["model", "method", "horizon", "level"], observed=True)
           .agg(MASE=("MASE", "mean"), AE=("AE", "sum"), AY=("AY", "sum")).reset_index())
    out["WAPE"] = 100 * out["AE"] / out["AY"]
    return out[["model", "method", "horizon", "level", "MASE", "WAPE"]]


# ------------------------------------------------------------------ графики
def plot_tree(hier, shares):
    """Схема иерархии, под названием узла его доля продаж в обучающей части."""
    pos, counter = {}, [0]

    def place(node):
        kids = hier.children.get(node)
        if not kids:
            pos[node] = (counter[0], -hier.depth[node])
            counter[0] += 1
        else:
            for k in kids:
                place(k)
            pos[node] = (np.mean([pos[k][0] for k in kids]), -hier.depth[node])

    place(hier.root)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    for node, (x, y) in pos.items():
        for k in hier.children.get(node, []):
            ax.plot([x, pos[k][0]], [y, pos[k][1]], color="gray", lw=1, zorder=1)
    for node, (x, y) in pos.items():
        ax.text(x, y, f"{node}\n{shares[node]:.1f} %", ha="center", va="center", fontsize=8,
                bbox=dict(boxstyle="round", fc="lightyellow" if node in hier.agg else "white",
                          ec="gray"), zorder=2)
    ax.set_title("Иерархия рядов: доля узла в продажах обучающей части")
    ax.set_xlabel("Узлы нижнего уровня")
    ax.set_ylabel("Уровень иерархии (0 - общий)")
    ax.set_yticks([0, -1, -2], [0, 1, 2])
    ax.set_xticks([])
    ax.set_xlim(-0.7, counter[0] - 0.3)
    ax.set_ylim(-2.5, 0.5)
    fig.tight_layout()


def plot_nodes(all_df, hier, n_test):
    """Недельные ряды всех узлов, тест выделен цветом."""
    n = len(hier.nodes)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.6 * rows), sharex=True)
    cut = len(all_df) - n_test
    for ax, node in zip(axes.ravel(), hier.nodes):
        s = all_df[node]
        ax.plot(s.index[:cut], s.values[:cut], lw=1, label="обучение")
        ax.plot(s.index[cut - 1:], s.values[cut - 1:], lw=1, color="tab:orange", label="тест")
        ax.set_title(f"{node} (уровень {hier.depth[node]})", fontsize=9)
        ax.set_ylabel("Единицы в неделю", fontsize=8)
        ax.grid(alpha=0.3)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Дата")
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle("Недельные ряды всех узлов иерархии", y=1.0)
    fig.tight_layout()


def plot_levels(long, nodes, model, horizon, methods=("base", "BU", "MinT")):
    """Факт, базовый и согласованные прогнозы для выбранных узлов."""
    sub = long[(long["model"] == model) & (long["horizon"] == horizon)]
    fig, axes = plt.subplots(len(nodes), 1, figsize=(13, 3 * len(nodes)), sharex=True)
    for ax, node in zip(np.atleast_1d(axes), nodes):
        g0 = sub[(sub["node"] == node) & (sub["method"] == "base")].sort_values("target")
        ax.plot(g0["target"], g0["y_true"], color="black", lw=1.6, label="факт")
        for m in methods:
            g = sub[(sub["node"] == node) & (sub["method"] == m)].sort_values("target")
            ax.plot(g["target"], g["y_pred"], marker="o", ms=3, lw=1, color=METHOD_COLORS[m],
                    label=m if m != "base" else "до согласования")
        ax.set_title(f"{node}: прогноз {model} на {F.steps(horizon)} вперёд")
        ax.set_ylabel("Единицы в неделю")
        ax.grid(alpha=0.3)
        ax.legend(ncol=len(methods) + 1, fontsize=8, loc="upper left")
    np.atleast_1d(axes)[-1].set_xlabel("Дата, на которую сделан прогноз")
    fig.tight_layout()


def plot_relative_change(levels, models):
    """Как согласование меняет MASE относительно базовых прогнозов, по уровням."""
    avg = levels.groupby(["model", "method", "level"], observed=True)["MASE"].mean().reset_index()
    names = list(LEVEL_NAMES.values())
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4), sharey=True)
    for ax, model in zip(np.atleast_1d(axes), models):
        sub = avg[avg["model"] == model]
        base = sub[sub["method"] == "base"].set_index("level")["MASE"]
        meths = [m for m in METHODS if m != "base"]
        width = 0.8 / len(meths)
        for i, m in enumerate(meths):
            g = sub[sub["method"] == m].set_index("level")["MASE"]
            vals = [100 * (g[name] / base[name] - 1) for name in names]
            ax.bar(np.arange(3) + (i - (len(meths) - 1) / 2) * width, vals, width,
                   color=METHOD_COLORS[m], label=m)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(3), names)
        ax.set_title(model)
        ax.set_xlabel("Уровень иерархии")
        ax.grid(axis="y", alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Изменение MASE после согласования, %")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("Согласование: изменение MASE относительно базовых прогнозов (меньше нуля лучше)",
                 y=1.02)
    fig.tight_layout()


def plot_horizon(levels, model):
    """Средний MASE по всем узлам в зависимости от горизонта и метода."""
    sub = (levels[levels["model"] == model].groupby(["method", "horizon"], observed=True)["MASE"]
           .mean().reset_index())
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in METHODS:
        g = sub[sub["method"] == m].sort_values("horizon")
        ax.plot(g["horizon"], g["MASE"], marker="o", color=METHOD_COLORS[m],
                label=m if m != "base" else "до согласования")
    ax.set_xticks(sorted(sub["horizon"].unique()))
    ax.set_title(f"Средний MASE по уровням и горизонтам, базовая модель {model}")
    ax.set_xlabel("Горизонт, недель")
    ax.set_ylabel("MASE")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
