import matplotlib.pyplot as plt
import re
import os


def parse_loss_file(file_path):
    """从单个 Loss 日志文件中解析 Epoch 和 Loss 数据。"""
    # ... (此函数无需修改) ...
    epochs, losses = [], []
    if not os.path.exists(file_path):
        print(f"警告: Loss 文件 '{file_path}' 未找到，将跳过。")
        return [], []
    with open(file_path, 'r') as f:
        for line in f:
            match = re.search(r"Epoch: \[(\d+)\].*?\((\d+\.\d+)\)", line)
            if match:
                epochs.append(int(match.group(1)))
                losses.append(float(match.group(2)))
    return epochs, losses


def parse_accuracy_file(file_path):
    """从单个 Accuracy 日志文件中解析 Epoch, Train Accuracy 和 Test Accuracy 数据 (每100个Epoch)。"""
    # ... (此函数无需修改) ...
    epochs, train_accs, test_accs = [], [], []
    if not os.path.exists(file_path):
        print(f"警告: Accuracy 文件 '{file_path}' 未找到，将跳过。")
        return [], [], []
    with open(file_path, 'r') as f:
        content = f.read()
    content += "\n\n"
    epoch_blocks = re.findall(r"==================== Data for Epoch (\d+) ====================\n(.*?)\n\n", content,
                              re.DOTALL)
    for block in epoch_blocks:
        epoch_num = int(block[0])
        if epoch_num > 0 and epoch_num % 50 == 0:
            data_lines = block[1]
            train_acc_match = re.search(r"train_accuracy\s+([\d\.]+)", data_lines)
            test_acc_match = re.search(r"test_accuracy\s+([\d\.]+)", data_lines)
            if train_acc_match and test_acc_match:
                epochs.append(epoch_num)
                train_accs.append(float(train_acc_match.group(1)))
                test_accs.append(float(test_acc_match.group(1)))
    return epochs, train_accs, test_accs


def plot_combined_performance_cvpr_style(configs, output_filename_base):
    """
    从多个日志文件中读取数据，并以 CVPR 风格在同一图表上绘制双 Y 轴的性能曲线。
    """
    # ... (绘图参数设置部分无需修改) ...
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Computer Modern Roman", "serif"],
        "font.size": 16,
        "axes.labelsize": 18,
        "axes.titlesize": 20,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
        "figure.figsize": (10, 6),
    })

    fig, ax1 = plt.subplots()
    ax2 = ax1.twinx()
    max_epoch = 0

    for config in configs:
        loss_epochs, losses = parse_loss_file(config['loss_file'])
        acc_epochs, train_accs, test_accs = parse_accuracy_file(config['acc_file'])

        if not loss_epochs and not acc_epochs: continue

        if loss_epochs: max_epoch = max(max_epoch, max(loss_epochs))
        if acc_epochs: max_epoch = max(max_epoch, max(acc_epochs))

        color = config['color']
        label_prefix = config['label']

        if acc_epochs:
            ax1.plot(acc_epochs, train_accs,
                     color=color, linestyle='--', linewidth=1.5,
                     label=f'{label_prefix} (Train Acc)')
            ax1.plot(acc_epochs, test_accs,
                     color=color, linestyle='-', linewidth=1.5, marker='o', markersize=2,
                     label=f'{label_prefix} (Test Acc)')
        if loss_epochs:
            ax2.plot(loss_epochs, losses,
                     color=color, linestyle=':', linewidth=1.5,
                     label=f'{label_prefix} (Loss)')

    # --- 格式化图表 ---
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy (%)')
    ax1.tick_params(axis='y')
    ax1.grid(True, which='both', linestyle='--', linewidth=0.3)

    # --- 这里是修改的关键 ---
    # 设置左侧 Y 轴 (Accuracy) 的显示范围
    ax1.set_ylim(55, 85)

    # 右 Y 轴 (Loss)
    ax2.set_ylabel('Loss')
    ax2.tick_params(axis='y')

    if max_epoch > 0:
        ax1.set_xlim(left=0, right=max_epoch * 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    # ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')  # 改为 'best' 让 matplotlib 自动选择最佳位置
    ax1.legend(lines1 + lines2, labels1 + labels2, loc=(0.68, 0.18))
    plt.title('Training Performance Comparison', weight='bold', y=1.03)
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
experiment_configs = [
    {
        'label': 'DYNACL',
        'loss_file': 'cifar-org-loss.txt',
        'acc_file': 'cifar-org-acc.txt',
        'color': '#D55E00'
    },
    {
        'label': 'SDACL',
        'loss_file': 'cifar-at2-loss.txt',
        'acc_file': 'cifar-at1-acc1.txt',
        'color': '#0072B2'
    }
]
output_image_name = 'performance_comparison_final'
plot_combined_performance_cvpr_style(experiment_configs, output_image_name)