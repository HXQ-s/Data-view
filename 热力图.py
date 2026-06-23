import re
import calendar
import os
import subprocess
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
import numpy as np

# ================== 配置 ==================
DATA_FILE = r"E:\Practice\look\look\a5_drought_output.txt"
OUTPUT_DIR = r"E:\Practice\look\look"  # 图片保存目录
CMAP_NAME = 'YlOrRd'
NAN_COLOR = '#f0f0f0'
TEXT_COLOR_NORMAL = 'black'
TEXT_COLOR_NAN = 'gray'
# 星期标签改为中文
WEEKDAY_LABELS = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
# 自定义中文月份名称
MONTH_NAMES_CN = ['一月', '二月', '三月', '四月', '五月', '六月',
                  '七月', '八月', '九月', '十月', '十一月', '十二月']
# =========================================

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def get_available_years(file_path):
    """扫描文件，返回所有出现过的年份集合（字符串）"""
    years = set()
    date_pattern = re.compile(r'\b(\d{4}-\d{2}-\d{2})\b')
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            match = date_pattern.search(line)
            if match:
                year = match.group(1)[:4]
                years.add(year)
    return sorted(years)


def load_year_data(file_path, target_year):
    """只加载指定年份的数据，返回字典 {date_str: 平均干旱指数}"""
    daily_values = defaultdict(list)
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            date_str = parts[1]
            if not date_str.startswith(target_year):
                continue
            try:
                value = float(parts[2])
            except ValueError:
                continue
            daily_values[date_str].append(value)
    daily_avg = {date: np.mean(vals) for date, vals in daily_values.items()}
    return daily_avg


def draw_month_calendar(ax, year_str, month, daily_data, vmin, vmax, cmap):
    """绘制单月日历热力图（中文月份标题）"""
    ax.clear()
    year_int = int(year_str)
    first_weekday, month_days = calendar.monthrange(year_int, month)

    rows, cols = 6, 7
    start_offset = first_weekday

    grid_color = np.zeros((rows, cols, 4), dtype=float)
    grid_text = [['' for _ in range(cols)] for __ in range(rows)]
    nan_rgba = mcolors.to_rgba(NAN_COLOR)

    for day in range(1, month_days + 1):
        date_str = f"{year_str}-{month:02d}-{day:02d}"
        cell_row = (start_offset + day - 1) // cols
        cell_col = (start_offset + day - 1) % cols
        if cell_row >= rows:
            continue

        if date_str in daily_data:
            value = daily_data[date_str]
            norm_val = (value - vmin) / (vmax - vmin) if vmax != vmin else 0.5
            color_rgba = cmap(norm_val)
            text_color = TEXT_COLOR_NORMAL
        else:
            color_rgba = nan_rgba
            text_color = TEXT_COLOR_NAN

        grid_color[cell_row, cell_col] = color_rgba
        grid_text[cell_row][cell_col] = str(day)

    ax.imshow(grid_color, aspect='equal', origin='upper')

    for i in range(rows):
        for j in range(cols):
            if grid_text[i][j]:
                rect = patches.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                         linewidth=0.8, edgecolor='gray', facecolor='none')
                ax.add_patch(rect)
                ax.text(j, i, grid_text[i][j],
                        ha='center', va='center', fontsize=8,
                        color=text_color)

    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    ax.set_xticks(np.arange(cols))
    ax.set_xticklabels(WEEKDAY_LABELS, fontsize=7)
    ax.set_yticks([])
    # 使用中文月份标题
    ax.set_title(MONTH_NAMES_CN[month - 1], fontsize=10, fontweight='bold', pad=8)
    ax.tick_params(axis='x', which='both', length=0)


def plot_calendar_heatmap(year_str, daily_data):
    """生成热力日历图并保存到文件"""
    if not daily_data:
        print(f"警告：{year_str} 年没有任何有效数据，无法生成图表。")
        return None

    months_with_data = {int(date.split('-')[1]) for date in daily_data.keys()}
    if not months_with_data:
        print(f"{year_str} 年无有效月份数据。")
        return None

    months_list = sorted(months_with_data)
    n_months = len(months_list)
    n_cols = min(4, n_months)
    n_rows = (n_months + n_cols - 1) // n_cols

    all_values = list(daily_data.values())
    vmin, vmax = min(all_values), max(all_values)
    if vmin == vmax:
        vmin = vmin - 0.1
        vmax = vmax + 0.1

    cmap = plt.get_cmap(CMAP_NAME)

    fig = plt.figure(figsize=(n_cols * 3.5, n_rows * 2.8))
    fig.suptitle(f"{year_str} 干旱指数热力日历图", fontsize=16, y=0.98)

    for idx, month in enumerate(months_list):
        ax = fig.add_subplot(n_rows, n_cols, idx + 1)
        draw_month_calendar(ax, year_str, month, daily_data, vmin, vmax, cmap)

    # 颜色条
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, cax=cbar_ax, orientation='vertical').set_label('干旱指数', fontsize=10)

    # 保存图片
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, f"drought_calendar_{year_str}.png")
    plt.tight_layout(rect=[0, 0, 0.90, 0.95])
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"图片已保存至：{output_path}")
    return output_path


def open_image(path):
    """用系统默认程序打开图片"""
    if os.name == 'nt':  # Windows
        os.startfile(path)
    else:
        subprocess.call(('open', path) if sys.platform == 'darwin' else ('xdg-open', path))


def main():
    try:
        years = get_available_years(DATA_FILE)
    except FileNotFoundError:
        print(f"错误：找不到文件 {DATA_FILE}，请检查路径。")
        return
    except Exception as e:
        print(f"读取文件出错：{e}")
        return

    if not years:
        print("文件中未解析到任何有效日期数据。")
        return

    print(f"数据文件中包含的年份：{', '.join(years)}")
    while True:
        choice = input(f"请输入要查看的年份（{years[0]} - {years[-1]}）：").strip()
        if choice in years:
            target_year = choice
            break
        print(f"无效年份，请从 {years} 中选择。")

    print(f"正在加载 {target_year} 年数据（大文件请稍候）...")
    daily_data = load_year_data(DATA_FILE, target_year)
    if not daily_data:
        print(f"{target_year} 年没有有效数据。")
        return
    print(f"加载完成，共 {len(daily_data)} 天有数据。")

    out_path = plot_calendar_heatmap(target_year, daily_data)
    if out_path:
        open_image(out_path)


if __name__ == "__main__":
    main()