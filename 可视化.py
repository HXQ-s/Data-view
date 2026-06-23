import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
import os
import sys

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 加载数据 ====================
A5_PATH = r"E:\Practice\look\look\a5_drought_output.txt"
print("正在加载数据...")
df = pd.read_csv(
    A5_PATH,
    sep='\t',
    names=['station_id', 'record_date', 'precip', 'drought_level'],
    dtype={'station_id': 'str', 'precip': 'float32', 'drought_level': 'category'},
    parse_dates=['record_date']
)
print(f"加载完成，共 {len(df):,} 行")

station_mean = df.groupby('station_id')['precip'].mean().sort_values()
top10_stations = station_mean.head(10).index.tolist()
station_order = station_mean.loc[top10_stations].index.tolist()

# ==================== 参数 ====================
x_min, x_max = 0, 1.5
x_vals = np.linspace(x_min, x_max, 300)
vertical_spacing = 1.2
normalize_density = True

# ==================== 计算KDE ====================
kde_results = []
for sid in station_order:
    prec = df[df['station_id'] == sid]['precip'].dropna().values
    if len(prec) < 2:
        continue
    kde = gaussian_kde(prec, bw_method='scott')
    dens = kde(x_vals)
    if normalize_density and dens.max() > 0:
        dens = dens / dens.max()
    kde_results.append((sid, dens))

if not kde_results:
    print("KDE计算失败")
    sys.exit()

# ==================== 渐变色：蓝 → 红 ====================
# 方法1：使用 coolwarm（蓝到红，中间白），映射值0~1对应站点1~10
cmap = plt.cm.coolwarm   # 蓝色(0) -> 红色(1)，但coolwarm蓝色在0值，红色在1值
n = len(kde_results)
colors = [cmap(1-i / (n - 1)) for i in range(n)]  # 站点1蓝色，站点10红色
# 若想更鲜艳，可改用 plt.cm.RdYlBu（红黄蓝）反向：蓝->红
# colors = [plt.cm.RdYlBu(1 - i/(n-1)) for i in range(n)]  # 这样也是蓝色->红色

# ==================== 绘图 ====================
fig, ax = plt.subplots(figsize=(11, 8), constrained_layout=False)
y_offsets = np.arange(len(kde_results)) * vertical_spacing
y_offsets = y_offsets[::-1]   # 最干旱在上方

for i, (sid, dens) in enumerate(kde_results):
    y_vals = dens + y_offsets[i]
    color = colors[i]
    ax.fill_between(x_vals, y_offsets[i], y_vals, alpha=0.7, color=color, linewidth=0.5)
    ax.plot(x_vals, y_vals, color=color, linewidth=1.2, alpha=0.9)

short_labels = [f"站点{i+1}" for i in range(len(kde_results))]
ax.set_yticks(y_offsets)
ax.set_yticklabels(short_labels[::-1])
ax.set_ylim(y_offsets.min() - 0.5, y_offsets.max() + 0.8)
ax.set_xlim(x_min, x_max)

ax.set_xlabel('日降水量 (mm)', fontsize=12, labelpad=8)
ax.set_ylabel('站点编号（按干旱程度降序）', fontsize=12, labelpad=8)
ax.set_title('降水量最少的10个站点 - 降水概率分布山脊图', fontsize=14, fontweight='bold', pad=20)
ax.grid(True, axis='x', alpha=0.3, linestyle='--')

# ==================== 右侧读图指南 ====================
guide_text = (
    "【读图指南】\n"
    "- 每条山脊线代表一个站点的降水概率分布。\n"
    "- 曲线越靠左（降水量小）→ 站点越干旱。\n"
    "- 曲线形状反映降水稳定性：\n"
    "  峰窄=降水集中；峰宽=降水波动大；\n"
    "  右拖尾=偶有大雨。\n"
    "- 本图中所有曲线高度归一化，\n"
    "  比较形状而非绝对值。\n"
    "- 颜色：红色（站点1，最干旱）→\n"
    "         蓝色（站点10，最不干旱）。"
)
ax.annotate(guide_text, xy=(1.02, 0.75), xycoords='axes fraction',
            fontsize=8, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='ivory', alpha=0.95, edgecolor='gray'))

# ==================== 右侧站点ID对照表 ====================
full_map = {f"站点{i+1}": station_order[i] for i in range(len(kde_results))}
id_text = "完整站点ID对照：\n" + "\n".join([f"{k}: {v}" for k, v in full_map.items()])
ax.annotate(id_text, xy=(1.02, 0.25), xycoords='axes fraction',
            fontsize=7, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.95, edgecolor='gray'))

plt.subplots_adjust(left=0.08, right=0.72, top=0.92, bottom=0.08)

output_path = 'ridgeline_blue_red.png'
plt.savefig(output_path, dpi=200, bbox_inches='tight', pad_inches=0.3)
print(f"图片已保存至：{output_path}")

if os.name == 'nt':
    os.startfile(output_path)
else:
    opener = 'open' if sys.platform == 'darwin' else 'xdg-open'
    os.system(f'{opener} "{output_path}"')
plt.close()