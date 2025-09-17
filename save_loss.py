import matplotlib.pyplot as plt
import re
import os


def parse_log_file(file_path):
    """
    从单个日志文件中解析 Epoch 和 Loss 数据。

    Args:
        file_path (str): 日志文件的路径。

    Returns:
        tuple: 包含两个列表的元组 (epochs, losses)，如果文件不存在或为空则返回 ([], [])。
    """
    epochs, losses = [], []

    if not os.path.exists(file_path):
        print(f"警告: 文件 '{file_path}' 未找到，将跳过此文件。")
        return [], []

    with open(file_path, 'r') as f:
        for line in f:
            match = re.search(r"Epoch: \[(\d+)\].*?\((\d+\.\d+)\)", line)
            if match:
                epochs.append(int(match.group(1)))
                losses.append(float(match.group(2)))

    return epochs, losses


def plot_multiple_losses_cvpr_style(file_configs, output_filename_base):
    """
    从多个日志文件中读取数据，并以 CVPR 风格在同一图表上绘制多条 Loss 曲线。

    Args:
        file_configs (list of dict): 每个字典包含 'path', 'label', 'color'。
        output_filename_base (str): 输出文件的前缀名（不含扩展名）。
    """
    # --- 设置 CVPR 风格的绘图参数 ---
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Computer Modern Roman", "serif"],
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 18,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "figure.figsize": (8, 5.5),
        # "text.usetex": True, # 如果安装了 LaTeX，取消注释以获得最佳效果
    })

    # --- 开始绘图 ---
    fig, ax = plt.subplots()

    max_epoch = 0  # 用于动态设置X轴范围

    # 循环处理每个文件配置
    for config in file_configs:
        epochs, losses = parse_log_file(config['path'])

        if not epochs:  # 如果文件为空或未找到，则跳过
            continue

        if max(epochs) > max_epoch:
            max_epoch = max(epochs)

        # 绘制当前文件的曲线
        ax.plot(epochs, losses,
                color=config.get('color', '#0072B2'),  # 获取颜色，如果未指定则使用默认
                linestyle='-',
                linewidth=1,  # 线条加粗
                marker=config.get('marker', 'o'),  # 获取标记样式
                markersize=1,
                label=config['label'])

    # 如果没有绘制任何数据，则退出
    if max_epoch == 0:
        print("所有输入文件均为空或未找到，无法生成图表。")
        return

    # --- 配置图表 ---
    ax.set_title('Comparison of Training Loss', weight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Average Loss')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    # 移除顶部和右侧的边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 优化坐标轴范围
    ax.set_xlim(left=0, right=max_epoch * 1.05)

    # 添加图例
    ax.legend()

    # 调整布局
    fig.tight_layout()

    # --- 保存图像 ---
    png_filename = f"{output_filename_base}.png"
    plt.savefig(png_filename, dpi=300, bbox_inches='tight')
    print(f"图像已保存为: {png_filename} (300 DPI)")

    pdf_filename = f"{output_filename_base}.pdf"
    plt.savefig(pdf_filename, bbox_inches='tight')
    print(f"图像已保存为: {pdf_filename} (Vector Format)")

    plt.show()


# --- 代码运行部分 ---

# 定义要比较的日志文件及其绘图属性
# 您可以轻松地在这里添加更多文件进行比较
files_to_plot = [
    {
        'path': 'cifar-org-loss.txt',
        'label': 'Standard Training',  # 图例中的标签
        'color': '#0072B2',  # 蓝色
        'marker': 'o'  # 圆形标记
    },
    {
        'path': 'cifar-at2-loss.txt',
        'label': 'Adversarial Training',
        'color': '#D55E00',  # 橙色
        'marker': 's'  # 方形标记
    }
]

# 定义输出图像的文件名
output_name = 'loss_comparison_plot2'

# 调用函数进行绘图和保存
plot_multiple_losses_cvpr_style(files_to_plot, output_name)