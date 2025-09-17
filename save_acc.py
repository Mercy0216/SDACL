import re
import matplotlib.pyplot as plt


def parse_accuracy_data(filename):
    """
    解析日志文件，提取epoch和三种准确率数据。

    Args:
      filename (str): 要解析的日志文件名。

    Returns:
      一个包含 epoch 和各类准确率列表的字典，如果文件未找到则返回 None。
    """
    epochs = []
    train_accuracies = []
    test_accuracies = []
    robust_accuracies = []

    try:
        with open(filename, 'r') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"错误: 文件 '{filename}' 未找到。请确保文件在正确的目录下。")
        return None

    pattern = re.compile(
        r"Epoch (\d+).*?"
        r"train_accuracy\s+([\d.]+)\n"
        r"test_accuracy\s+([\d.]+)\n"
        r"test_robust_accuracy\s+([\d.]+)",
        re.DOTALL
    )

    matches = pattern.finditer(content)

    for match in matches:
        epochs.append(int(match.group(1)))
        train_accuracies.append(float(match.group(2)))
        test_accuracies.append(float(match.group(3)))
        robust_accuracies.append(float(match.group(4)))

    return {
        'epochs': epochs,
        'train_accuracy': train_accuracies,
        'test_accuracy': test_accuracies,
        'test_robust_accuracy': robust_accuracies
    }


def plot_for_publication(data_at1, data_org, show_robust_accuracies=True,
                         output_filename='accuracy_comparison_cvpr_style.png'):
    """
    以符合学术出版物的风格，在单个图表中可视化两种训练模式的准确率。

    Args:
      data_at1 (dict): 从 cifar-at1.txt 解析的数据。
      data_org (dict): 从 cifar-org.txt 解析的数据。
      show_robust_accuracies (bool): 控制是否在图中显示鲁棒性准确率。
      output_filename (str): 输出图像的文件名。
    """
    if not data_at1 or not data_org:
        print("数据加载失败，无法生成图表。")
        return

    # --- 设置绘图风格 (CVPR/NeurIPS Style) ---
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 11
    plt.rcParams['figure.figsize'] = (10, 7)

    # --- 准备数据 ---
    epochs1 = [0] + data_at1['epochs']
    train_acc1 = [0] + data_at1['train_accuracy']
    test_acc1 = [0] + data_at1['test_accuracy']

    epochs2 = [0] + data_org['epochs']
    train_acc2 = [0] + data_org['train_accuracy']
    test_acc2 = [0] + data_org['test_accuracy']

    # --- 开始绘图 ---
    fig, ax = plt.subplots()

    # 绘制 cifar-at1 的数据
    ax.plot(epochs1, train_acc1, color='blue', linestyle='-', marker='o', markersize=4,
            label='cifar-at1 Train Accuracy')
    ax.plot(epochs1, test_acc1, color='cyan', linestyle='--', marker='s', markersize=4, label='cifar-at1 Test Accuracy')

    # 绘制 cifar-org 的数据
    ax.plot(epochs2, train_acc2, color='red', linestyle='-', marker='o', markersize=4, label='cifar-org Train Accuracy')
    ax.plot(epochs2, test_acc2, color='orange', linestyle='--', marker='s', markersize=4,
            label='cifar-org Test Accuracy')

    # 根据可控变量决定是否绘制鲁棒性准确率
    if show_robust_accuracies:
        robust_acc1 = [0] + data_at1['test_robust_accuracy']
        robust_acc2 = [0] + data_org['test_robust_accuracy']
        ax.plot(epochs1, robust_acc1, color='magenta', linestyle=':', marker='^', markersize=4,
                label='cifar-at1 Robust Test Accuracy')
        ax.plot(epochs2, robust_acc2, color='yellow', linestyle=':', marker='^', markersize=4,
                label='cifar-org Robust Test Accuracy')
        # 设置Y轴范围为 0-100
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 10))
    else:
        # 如果不显示鲁棒性数据，则将Y轴范围设置为 50-100
        ax.set_ylim(55, 90)
        ax.set_yticks(range(50, 91, 5))

    # --- 设置图表元素 ---
    ax.set_title('CIFAR-10 Training Performance Comparison', fontsize=16, pad=15)
    ax.set_xlabel('Epoch', fontsize=14)
    ax.set_ylabel('Accuracy (%)', fontsize=14)

    # 设置X轴范围和刻度
    ax.set_xlim(0, 950)  # 终点设为950，与您的数据一致
    ax.set_xticks(range(0, 951, 50))
    ax.tick_params(axis='x', rotation=45)

    # 添加图例
    ax.legend(loc='lower right', frameon=True, shadow=False)

    # 添加网格线
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, color='gray', alpha=0.5)

    # 优化布局
    plt.tight_layout()

    # 保存为高分辨率图像
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')

    # 显示图表
    plt.show()


# --- 主程序入口 ---
if __name__ == "__main__":
    # 解析两个文件的数据
    data_at1 = parse_accuracy_data('cifar-at2-acc.txt')
    data_org = parse_accuracy_data('cifar-org.txt')

    # --- 在这里控制是否显示鲁棒性数据 ---

    # 场景1: 显示鲁棒性准确率，Y轴从0开始
    print("正在生成包含鲁棒性准确率的图表...")
    plot_for_publication(data_at1, data_org, show_robust_accuracies=True, output_filename='accuracy_with_robust2.png')

    # 场景2: 不显示鲁棒性准确率，Y轴从50开始
    print("\n正在生成不含鲁棒性准确率的图表...")
    plot_for_publication(data_at1, data_org, show_robust_accuracies=False,
                         output_filename='accuracy_without_robust2.png')