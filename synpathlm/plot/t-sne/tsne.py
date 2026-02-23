# [file name]: tsne_visualization.py
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import os
from matplotlib.patches import Patch
from collections import defaultdict

def load_embeddings(embeddings_path, info_path):
    """加载嵌入向量和token信息"""
    print(f"Loading embeddings from {embeddings_path}...")
    embeddings = np.load(embeddings_path)
    
    print(f"Loading token info from {info_path}...")
    with open(info_path, 'rb') as f:
        token_info = pickle.load(f)
    
    print(f"Loaded {len(embeddings)} embeddings with shape {embeddings.shape}")
    print(f"Loaded {len(token_info)} token info entries")
    
    return embeddings, token_info

def create_category_color_map():
    """创建分类颜色映射（优化版，避免相似颜色）"""
    # 元素分组的颜色 - 重新分配以避免颜色相近
    element_group_colors = {
        'alkali_metal': '#1f77b4',      # 蓝色
        'alkaline_earth': '#aec7e8',    # 浅蓝色
        'transition_metal': '#ff7f0e',  # 橙色
        'post_transition': '#ffbb78',   # 浅橙色
        'metalloid': '#2ca02c',         # 绿色
        'nonmetal': '#98df8a',          # 浅绿色
        'lanthanide': '#d62728',        # 红色
        'actinide': '#ff9896',          # 浅红色
    }
    
    # 数字的颜色
    number_color = '#06D6A0'              # 青色
    
    return element_group_colors, number_color

def get_category_stats(token_info):
    """获取各类别的统计信息"""
    stats = defaultdict(int)
    element_group_stats = defaultdict(int)
    
    for info in token_info:
        category = info['category']
        stats[category] += 1
        
        if category == 'element':
            element_group = info.get('element_group', 'unknown')
            element_group_stats[element_group] += 1
    
    return stats, element_group_stats

# perplexity=30
def perform_tsne(embeddings, perplexity=15, n_iter=1000, random_state=42):
    """执行t-SNE降维"""
    print(f"Performing t-SNE with perplexity={perplexity}, n_iter={n_iter}...")
    
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        random_state=random_state,
        init='pca',
        learning_rate='auto'
    )
    
    tsne_results = tsne.fit_transform(embeddings)
    
    print(f"t-SNE completed. Shape: {tsne_results.shape}")
    return tsne_results

def visualize_tsne(tsne_results, token_info, output_path=None):
    """可视化t-SNE结果（按需求优化：去统计、去标题、白背景、显示坐标轴 + 增大图例）"""
    print("Creating enhanced visualization...")
    
    # 设置全局字体和图表样式
    # 指定字体族，确保中文字符正常显示
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    plt.rcParams.update({
        'font.size': 12,           # 全局基础字体大小
        'axes.titlesize': 16,      # 标题字体大小（虽然后续移除标题，保留配置不影响）
        'axes.labelsize': 28,      # 坐标轴标签字体大小28
        'legend.fontsize': 12,     # 【修改1：全局图例字体基线从24调小到12】
    })
    
    # 创建颜色映射
    element_group_colors, number_color = create_category_color_map()
    
    # 准备数据
    x = tsne_results[:, 0]
    y = tsne_results[:, 1]
    
    # 创建图形 - 指定图形尺寸为20x16英寸
    fig, ax = plt.subplots(figsize=(20, 16))
    
    # 统计各类别的数量
    category_counts = defaultdict(int)
    element_group_counts = defaultdict(int)
    
    # 分别绘制不同类型的点
    for i, info in enumerate(token_info):
        category = info['category']
        token = info['token']
        
        # 统计
        category_counts[category] += 1
        
        # 处理元素类别
        if category == 'element':
            element_group = info.get('element_group', 'unknown')
            element_group_counts[element_group] += 1
            # 获取颜色映射，未知组别使用灰色
            color = element_group_colors.get(element_group, '#808080')
            
            # 绘制元素点 - 使用圆形标记
            ax.scatter(
                x[i], y[i], 
                c=color,              # 点填充颜色
                s=1600,               # 【修改2：散点大小从800增大到1600】
                alpha=0.85,           # 透明度（0-1，1为完全不透明）
                edgecolors='white',    # 点边缘颜色为白色
                linewidth=1.5,        # 点边缘线宽从1.0增大到1.5
                zorder=3,             # 绘制顺序，值越大越靠上
                marker='o'            # 标记形状：'o'为圆形
            )
            
            # 在点上添加元素标签（元素符号）
            ax.text(
                x[i], y[i],           # 文字位置（点的坐标）
                token,                # 要显示的文字
                fontsize=24,          # 【修改3：字体大小从14增大到24】
                ha='center',          # 水平对齐方式：居中
                va='center',         # 垂直对齐方式：居中
                fontweight='bold',   # 字体粗细：粗体
                color='black',        # 文字颜色：黑色
                zorder=4              # 绘制顺序，确保文字在最上层
            )
        
        # 处理数字类别
        elif category == 'number':
            # 绘制数字点 - 使用圆形标记
            ax.scatter(
                x[i], y[i], 
                c=number_color,       # 使用专门为数字定义的颜色
                s=1600,               # 【修改4：散点大小从800增大到1600】
                alpha=0.85,           # 透明度
                edgecolors='white',   # 点边缘颜色
                linewidth=1.5,        # 边缘线宽从1.0增大到1.5
                zorder=3,             # 绘制顺序
                marker='o'            # 标记形状：圆形
            )
            
            # 在点上添加数字标签
            ax.text(
                x[i], y[i], 
                token, 
                fontsize=24,          # 【修改5：字体大小从14增大到24】
                ha='center',          # 水平居中
                va='center',         # 垂直居中
                fontweight='bold',   # 粗体
                color='black',        # 文字颜色：黑色
                zorder=4              # 绘制顺序
            )
        
        # 处理其他类别（非元素和非数字） - 用灰色表示
        else:
            # 绘制灰色点 - 使用圆形标记
            ax.scatter(
                x[i], y[i], 
                c='#AAAAAA',          # 颜色：中等灰色
                s=1600,               # 【修改6：散点大小从800增大到1600】
                alpha=0.7,            # 透明度略低，显得不那么突出
                edgecolors='white',   # 点边缘颜色
                linewidth=1.5,        # 边缘线宽从1.0增大到1.5
                zorder=2,             # 绘制顺序较低，在底层
                marker='o'            # 标记形状：圆形
            )
            # 不显示其他类别的标签
    
    # 创建图例项
    legend_elements = []
    legend_labels_with_counts = []
    
    # 添加元素分组图例（按特定顺序排列）
    element_group_order = [
        'alkali_metal',
        'alkaline_earth',
        'transition_metal',
        'post_transition',
        'metalloid',
        'nonmetal',
        'lanthanide',
        'actinide'
    ]


    # 在元素分组循环前，定义映射表
    group_name_map = {
        'alkali_metal': 'Alkali Metals',
        'alkaline_earth': 'Alkaline Earth Metals',
        'transition_metal': 'Transition Metals',
        'post_transition': 'Post-transition Metals',
        'metalloid': 'Metalloids',
        'nonmetal': 'Nonmetals',
        'lanthanide': 'Lanthanides',
        'actinide': 'Actinides'
    }

    # 然后在循环中使用
    for group in element_group_order:
        if group in element_group_colors and group in element_group_counts:
            color = element_group_colors[group]
            count = element_group_counts[group]
            # 从映射表中获取自定义标签，默认值保留原格式
            label = group_name_map.get(group, group.replace('_', ' ').title())
            label_with_count = f"{label} ({count})"

            # 创建图例句柄（颜色块）
            legend_elements.append(
                Patch(
                    facecolor=color,   # 填充颜色
                    edgecolor='white', # 边缘颜色
                    label=label,       # 标签文本
                    linewidth=2.0      # 图例色块边缘线宽
                )
            )
            legend_labels_with_counts.append(label_with_count)
    
    # 添加数字图例
    if 'number' in category_counts:
        count = category_counts['number']
        legend_elements.append(
            Patch(
                facecolor=number_color,  # 数字专用颜色
                edgecolor='white',      # 白色边缘
                label='Number',         # 标签文本
                linewidth=2.0           # 数字图例色块边缘线宽
            )
        )
        legend_labels_with_counts.append(f"Numbers ({count})")
    
    # 计算其他token的数量
    other_count = 0
    for category, count in category_counts.items():
        if category not in ['element', 'number']:
            other_count += count
    
    # 添加其他token图例
    if other_count > 0:
        legend_elements.append(
            Patch(
                facecolor='#AAAAAA',    # 灰色填充
                edgecolor='white',     # 白色边缘
                label='Other',         # 标签文本
                linewidth=2.0          # 其他图例色块边缘线宽
            )
        )
        legend_labels_with_counts.append(f"Other Tokens ({other_count})")
    
    # 添加图例（使用自定义标签包含数量）
    if legend_elements:
        legend = ax.legend(
            legend_elements,           # 图例句柄列表
            legend_labels_with_counts, # 图例标签列表
            loc='upper left',          # 图例位置：左上角
            bbox_to_anchor=(1.02, 1),  # 将图例放在绘图区域外的右侧
            borderaxespad=0,           # 图例与坐标轴之间的间距
            frameon=True,              # 显示图例外框
            fancybox=True,             # 使用圆角边框
            shadow=True,               # 添加阴影效果
            title="Token Categories (Count)",  # 图例标题
            # TODO
            title_fontsize=24,         # 【修改7：图例标题字体从36调小到18】
            prop={'size': 24}          # 【修改8：图例标签字体从36调小到16】
        )
    
    # 移除图表标题
    # 显示坐标轴（保留坐标轴标签）
    ax.set_xlabel('Dimension 1', fontsize=32, labelpad=15)  # x轴标签字体32
    ax.set_ylabel('Dimension 2', fontsize=32, labelpad=15)  # y轴标签字体32
    
    # 背景改为纯白色
    ax.set_facecolor('white')  # 坐标轴区域背景色：纯白色
    fig.patch.set_facecolor('white')  # 整个图形背景色：纯白色
    
    # 添加网格线（保留，不影响背景效果，如需移除可注释此行）
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)  # 网格线：透明度0.3，虚线样式，线宽0.8
    
    # 移除右下角统计文本框
    # 调整布局，确保所有元素都显示在图形区域内
    plt.tight_layout()
    
    # 保存或显示图像
    if output_path:
        # 保存图形，DPI=300（高分辨率），bbox_inches='tight'确保边框紧凑
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Plot saved to {output_path}")
    
    plt.show()  # 显示图形
    
    return fig, ax

def main():
    # 配置参数
    embeddings_path = "/lab/Jky/code/SynPathLM/synpathlm/plot/t-sne/embedding_analysis/token_embeddings.npy"
    info_path = "/lab/Jky/code/SynPathLM/synpathlm/plot/t-sne/embedding_analysis/token_info.pkl"
    output_dir = "/lab/Jky/code/SynPathLM/synpathlm/plot/t-sne/visualization"
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据
    embeddings, token_info = load_embeddings(embeddings_path, info_path)
    
    # 检查数据一致性
    if len(embeddings) != len(token_info):
        print(f"Warning: Mismatch between embeddings ({len(embeddings)}) and token info ({len(token_info)})")
        # 取较小的大小
        min_len = min(len(embeddings), len(token_info))
        embeddings = embeddings[:min_len]
        token_info = token_info[:min_len]
    
    # 执行t-SNE
    tsne_results = perform_tsne(
        embeddings, 
        perplexity=min(10, len(embeddings) - 1),
        n_iter=2000,
        random_state=42
    )
    
    # 保存t-SNE结果
    tsne_output_path = os.path.join(output_dir, "tsne_results.npy")
    np.save(tsne_output_path, tsne_results)
    print(f"t-SNE results saved to {tsne_output_path}")
    
    # 获取统计数据
    stats, element_stats = get_category_stats(token_info)
    print("\n=== Category Statistics ===")
    print("Main Categories:")
    for category, count in sorted(stats.items()):
        print(f"  {category}: {count}")
    
    print("\nElement Groups:")
    for group, count in sorted(element_stats.items()):
        print(f"  {group}: {count}")
    
    # 可视化
    plot_path = os.path.join(output_dir, "tsne_visualization_optimized.png")  # 重命名优化后的图片，避免覆盖原文件
    fig, ax = visualize_tsne(tsne_results, token_info, plot_path)
    
    

if __name__ == "__main__":
    main()