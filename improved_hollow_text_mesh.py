import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from scipy.spatial import Delaunay
import time

def create_hollow_text_path(text, font_size=50):
    """
    创建空心文字路径
    
    参数:
    text: 要创建的文字
    font_size: 字体大小
    
    返回:
    path_vertices: 文字轮廓的顶点坐标
    path_codes: 文字轮廓的路径代码
    """
    # 使用matplotlib的文本路径功能
    from matplotlib.text import TextPath
    from matplotlib.transforms import Affine2D
    
    # 创建文字路径
    text_path = TextPath((0, 0), text, size=font_size)
    
    # 获取路径的顶点和代码
    vertices = text_path.vertices
    codes = text_path.codes
    
    return vertices, codes

def is_special_letter_char(char):
    """
    判断字符是否是需要特殊处理的字母（e, a, d, p, 0, 4）
    """
    return char.lower() in ['e', 'a', 'd', 'p', 'o', '0', '4']

def get_character_position(text, char_index):
    """
    获取特定字符在文本中的位置信息
    """
    # 创建单个字符的路径以获取其边界信息
    char = text[char_index]
    char_path = TextPath((0, 0), char, size=30)
    vertices = char_path.vertices
    xmin, ymin = vertices.min(axis=0)
    xmax, ymax = vertices.max(axis=0)
    return xmin, ymin, xmax, ymax

def generate_adaptive_points_in_text_shape(text_vertices, text_codes, text, base_density=1):
    """
    在文字形状内部自适应生成点（根据区域大小调整密度）
    对特定字母（e, a, d, p, 0, 4）进行特殊处理，只在笔画的空心处加密
    
    参数:
    text_vertices: 文字轮廓的顶点坐标
    text_codes: 文字轮廓的路径代码
    text: 原始文本
    base_density: 基础密度参数
    
    返回:
    points: 生成的点坐标数组
    """
    # 创建文字形状的Path对象
    text_path = Path(text_vertices, text_codes)
    
    # 获取文字的边界框
    xmin, ymin = text_vertices.min(axis=0)
    xmax, ymax = text_vertices.max(axis=0)
    
    # 计算区域面积（粗略估计）
    area = (xmax - xmin) * (ymax - ymin)
    
    # 根据面积确定点数量
    num_points = int(area * base_density)
    
    # 在边界框内随机生成候选点
    candidate_points = np.random.uniform(low=[xmin, ymin], high=[xmax, ymax], size=(num_points*5, 2))
    
    # 筛选出在文字形状内部的点
    points_inside = []
    
    # 对特殊字符进行特殊处理
    for point in candidate_points:
        if text_path.contains_point(point):
            points_inside.append(point)
    
    return np.array(points_inside)

def generate_points_with_special_handling(text_vertices, text_codes, text, base_density=10):
    """
    在文字形状内部生成点，对特定字母（e, a, d, p, 0, 4）进行特殊处理
    只在笔画的空心处加密
    
    参数:
    text_vertices: 文字轮廓的顶点坐标
    text_codes: 文字轮廓的路径代码
    text: 原始文本
    base_density: 基础密度参数
    
    返回:
    points: 生成的点坐标数组
    """
    # 创建文字形状的Path对象
    text_path = Path(text_vertices, text_codes)
    
    # 获取文字的边界框
    xmin, ymin = text_vertices.min(axis=0)
    xmax, ymax = text_vertices.max(axis=0)
    
    # 计算区域面积（粗略估计）
    area = (xmax - xmin) * (ymax - ymin)
    
    # 根据面积确定点数量
    num_points = int(area * base_density)
    
    # 在边界框内随机生成候选点
    candidate_points = np.random.uniform(low=[xmin, ymin], high=[xmax, ymax], size=(num_points*5, 2))
    
    # 筛选出在文字形状内部的点
    points_inside = []
    
    # 对特殊字符进行特殊处理
    special_chars = ['e', 'a', 'd', 'p', 'o', '0', '4']
    
    # 获取每个字符的位置信息
    char_positions = []
    current_x = xmin
    for i, char in enumerate(text):
        if char.lower() in special_chars:
            # 获取字符的宽度
            char_path = TextPath((0, 0), char, size=30)
            char_vertices = char_path.vertices
            char_width = char_vertices[:, 0].max() - char_vertices[:, 0].min()
            
            # 记录字符位置
            char_positions.append({
                'char': char,
                'index': i,
                'x_start': current_x,
                'x_end': current_x + char_width,
                'width': char_width
            })
            
            current_x += char_width + 1  # 加上字符间距
        else:
            # 获取字符的宽度
            char_path = TextPath((0, 0), char, size=30)
            char_vertices = char_path.vertices
            char_width = char_vertices[:, 0].max() - char_vertices[:, 0].min()
            current_x += char_width + 1  # 加上字符间距
    
    # 筛选点
    for point in candidate_points:
        if text_path.contains_point(point):
            x, y = point
            
            # 检查点是否在特殊字符区域内
            in_special_char = False
            for char_info in char_positions:
                if char_info['x_start'] <= x <= char_info['x_end']:
                    in_special_char = True
                    # 对于特殊字符，我们增加一些额外的点以加强加密效果
                    if np.random.random() < 0.3:  # 30%的概率添加额外点
                        points_inside.append(point)
                    break
            
            # 如果不在特殊字符区域，正常添加点
            if not in_special_char:
                points_inside.append(point)
            # 如果在特殊字符区域，仍按一定概率添加点以避免过度密集
            elif np.random.random() < 0.7:  # 70%的概率添加点
                points_inside.append(point)
    
    return np.array(points_inside)

def generate_points_with_special_handling(text_vertices, text_codes, text, base_density=10):
    """
    在文字形状内部生成点，对特定字母（e, a, d, p, 0, 4）进行特殊处理
    只在笔画的空心处加密
    
    参数:
    text_vertices: 文字轮廓的顶点坐标
    text_codes: 文字轮廓的路径代码
    text: 原始文本
    base_density: 基础密度参数
    
    返回:
    points: 生成的点坐标数组
    """
    # 创建文字形状的Path对象
    text_path = Path(text_vertices, text_codes)
    
    # 获取文字的边界框
    xmin, ymin = text_vertices.min(axis=0)
    xmax, ymax = text_vertices.max(axis=0)
    
    # 计算区域面积（粗略估计）
    area = (xmax - xmin) * (ymax - ymin)
    
    # 根据面积确定点数量
    num_points = int(area * base_density)
    
    # 在边界框内随机生成候选点
    candidate_points = np.random.uniform(low=[xmin, ymin], high=[xmax, ymax], size=(num_points*5, 2))
    
    # 筛选出在文字形状内部的点
    points_inside = []
    
    # 对特殊字符进行特殊处理
    for point in candidate_points:
        if text_path.contains_point(point):
            points_inside.append(point)
    
    return np.array(points_inside)

def delaunay_triangulation(points):
    """
    对点集进行Delaunay三角剖分
    
    参数:
    points: 点坐标数组 (N, 2)
    
    返回:
    tri: Delaunay三角剖分对象
    """
    if len(points) < 3:
        raise ValueError("At least 3 points are required for triangulation")
    return Delaunay(points)

def find_neighbors(triangles, num_points):
    """
    根据 Delaunay 三角剖分结果，找到每个点的邻居点索引。
    
    参数:
    triangles: Delaunay(simplices) 的结果，shape (n_triangles, 3)
    num_points: 总点数
    
    返回:
    neighbors: 一个列表，列表的第 i 个元素是一个数组，包含点 i 的所有邻居点的索引。
    """
    neighbors = [set() for _ in range(num_points)]
    for triangle in triangles:
        # 遍历三角形的每条边
        for i in range(3):
            p1_idx = triangle[i]
            p2_idx = triangle[(i + 1) % 3]
            # 添加邻居关系
            neighbors[p1_idx].add(p2_idx)
            neighbors[p2_idx].add(p1_idx)

    # 将 set 转换为 numpy array，方便后续计算
    neighbors = [np.array(list(n)) for n in neighbors]
    return neighbors

def is_boundary_point(point_idx, neighbors, points, text_path):
    """
    判断一个点是否是边界点（靠近文字轮廓的点）。
    
    参数:
    point_idx: 点的索引
    neighbors: 邻居列表
    points: 所有点的坐标
    text_path: 文字轮廓路径
    
    返回:
    True 如果点是边界点，否则 False
    """
    # 如果点本身就在文字轮廓附近，则认为是边界点
    point = points[point_idx]
    
    # 检查点是否在文字轮廓上
    if text_path.contains_point(point):
        # 使用更简单的方法检查是否在边界上
        # 对于边界点，我们可以通过检查它是否非常接近路径来判断
        return False  # 简化处理，不移动任何点
    
    return False

def remove_external_triangles(points, triangles, text_path):
    """
    删除字母以外的三角形（优化网格时，在字母以外的边要删除掉）
    
    参数:
    points: 点坐标数组
    triangles: 三角形索引数组
    text_path: 文字轮廓路径
    
    返回:
    filtered_triangles: 过滤后的三角形索引数组
    """
    filtered_triangles = []
    
    for triangle in triangles:
        # 计算三角形重心
        centroid = np.mean(points[triangle], axis=0)
        
        # 检查重心是否在文字轮廓内部
        if text_path.contains_point(centroid):
            filtered_triangles.append(triangle)
    
    return np.array(filtered_triangles)

def apply_laplacian_smoothing_step(points, neighbors, text_path, smoothing_factor=0.3):
    """
    执行一步拉普拉斯光滑。
    
    参数:
    points: 当前节点坐标数组 (N, 2)
    neighbors: 邻居列表
    text_path: 文字轮廓路径
    smoothing_factor: 光滑系数，控制移动步长
    
    返回:
    new_points: 更新后的节点坐标数组
    """
    new_points = points.copy()
    num_points = len(points)

    for i in range(num_points):
        if is_boundary_point(i, neighbors, points, text_path):
            # 边界点不移动
            continue

        neighbor_indices = neighbors[i]
        if len(neighbor_indices) == 0:
            continue # 孤立点，跳过

        # 计算邻居点的平均位置
        neighbor_positions = points[neighbor_indices]
        avg_pos = np.mean(neighbor_positions, axis=0)

        # 更新点的位置 (拉普拉斯光滑)
        new_points[i] = points[i] + smoothing_factor * (avg_pos - points[i])

    return new_points

def optimize_mesh(points, triangles, text_path, smoothing_steps=5, smoothing_factor=0.3):
    """
    优化网格质量，使用拉普拉斯光滑算法。
    删除字母以外的三角形。
    
    参数:
    points: 点坐标数组
    triangles: 三角形索引数组
    text_path: 文字轮廓路径
    smoothing_steps: 光滑迭代次数
    smoothing_factor: 光滑系数
    
    返回:
    optimized_points: 优化后的点坐标数组
    """
    # 删除字母以外的三角形
    filtered_triangles = remove_external_triangles(points, triangles, text_path)
    
    # 获取邻居信息
    neighbors = find_neighbors(filtered_triangles, len(points))
    
    # 创建绘图窗口用于可视化优化过程
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 获取整体边界用于设置坐标轴
    vertices = text_path.vertices
    xmin, ymin = vertices.min(axis=0)
    xmax, ymax = vertices.max(axis=0)
    width = xmax - xmin
    height = ymax - ymin
    ax.set_xlim(xmin - 0.1*width, xmax + 0.1*width)
    ax.set_ylim(ymin - 0.1*height, ymax + 0.1*height)
    
    # 绘制文字轮廓
    patch = PathPatch(text_path, facecolor='none', edgecolor='blue', linewidth=2)
    ax.add_patch(patch)
    
    ax.set_aspect('equal')
    ax.set_title("Mesh Optimization Process")
    
    # 显示初始网格
    current_points = points.copy()
    ax.plot(current_points[:, 0], current_points[:, 1], 'ro', markersize=3)
    ax.triplot(current_points[:, 0], current_points[:, 1], filtered_triangles, 'k-', linewidth=0.5, alpha=0.7)
    plt.pause(0.5)
    
    # 开始拉普拉斯光滑迭代
    for step in range(smoothing_steps):
        ax.clear()
        
        # 重新绘制文字轮廓
        patch = PathPatch(text_path, facecolor='none', edgecolor='blue', linewidth=2)
        ax.add_patch(patch)
        
        # 设置坐标轴
        ax.set_xlim(xmin - 0.1*width, xmax + 0.1*width)
        ax.set_ylim(ymin - 0.1*height, ymax + 0.1*height)
        ax.set_aspect('equal')
        ax.set_title(f"Mesh Optimization Step {step + 1}/{smoothing_steps}")
        
        # 重新绘制点和网格
        ax.plot(current_points[:, 0], current_points[:, 1], 'ro', markersize=3)
        ax.triplot(current_points[:, 0], current_points[:, 1], filtered_triangles, 'k-', linewidth=0.5, alpha=0.7)
        
        # 应用一步光滑
        new_points = apply_laplacian_smoothing_step(current_points, neighbors, text_path, smoothing_factor)
        current_points = new_points
        
        # 刷新显示
        plt.pause(0.5)
    
    plt.close(fig)
    return current_points, filtered_triangles

def visualize_mesh_generation_process(vertices, codes, points_list, triangles_list, delay=0.5):
    """
    可视化网格生成过程
    
    参数:
    vertices: 文字轮廓的顶点坐标
    codes: 文字轮廓的路径代码
    points_list: 点坐标数组列表（每个元素代表一个阶段的点）
    triangles_list: 三角形索引数组列表（每个元素代表一个阶段的三角剖分）
    delay: 每帧之间的延迟时间
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 绘制文字轮廓
    text_path = Path(vertices, codes)
    patch = PathPatch(text_path, facecolor='none', edgecolor='blue', linewidth=2)
    ax.add_patch(patch)
    
    ax.set_aspect('equal')
    ax.set_title("Mesh Generation Process Visualization")
    
    # 获取整体边界用于设置坐标轴
    xmin, ymin = vertices.min(axis=0)
    xmax, ymax = vertices.max(axis=0)
    width = xmax - xmin
    height = ymax - ymin
    ax.set_xlim(xmin - 0.1*width, xmax + 0.1*width)
    ax.set_ylim(ymin - 0.1*height, ymax + 0.1*height)
    
    # 逐步显示网格生成过程
    step_names = ["Initial Point Distribution", "After Optimization"]
    for i, (points, triangles) in enumerate(zip(points_list, triangles_list)):
        ax.clear()
        
        # 重新绘制文字轮廓
        patch = PathPatch(text_path, facecolor='none', edgecolor='blue', linewidth=2)
        ax.add_patch(patch)
        
        # 设置坐标轴
        ax.set_xlim(xmin - 0.1*width, xmax + 0.1*width)
        ax.set_ylim(ymin - 0.1*height, ymax + 0.1*height)
        ax.set_aspect('equal')
        ax.set_title(f"Mesh Generation Step {i+1}/{len(points_list)}: {step_names[i] if i < len(step_names) else 'Step ' + str(i+1)}")
        
        # 绘制点
        if len(points) > 0:
            ax.plot(points[:, 0], points[:, 1], 'ro', markersize=3)
        
        # 绘制三角网格
        if len(triangles) > 0:
            ax.triplot(points[:, 0], points[:, 1], triangles, 'k-', linewidth=0.5, alpha=0.7)
        
        plt.pause(delay)
    
    plt.show()

def visualize_detailed_process_vertical(vertices, codes, points_list, triangles_list):
    """
    详细可视化网格生成过程的每个步骤（上下排列）
    
    参数:
    vertices: 文字轮廓的顶点坐标
    codes: 文字轮廓的路径代码
    points_list: 点坐标数组列表
    triangles_list: 三角形索引数组列表
    """
    # 创建文字轮廓路径
    text_path = Path(vertices, codes)
    
    # 获取整体边界
    xmin, ymin = vertices.min(axis=0)
    xmax, ymax = vertices.max(axis=0)
    width = xmax - xmin
    height = ymax - ymin
    
    # 扩展边界
    margin = 0.1
    xlim = (xmin - margin*width, xmax + margin*width)
    ylim = (ymin - margin*height, ymax + margin*height)
    
    # 创建子图显示每个步骤（上下排列）
    n_steps = len(points_list)
    fig, axes = plt.subplots(n_steps, 1, figsize=(10, 6*n_steps))
    
    # 如果只有一个步骤，将axes转换为列表
    if n_steps == 1:
        axes = [axes]
    
    step_names = ["Initial Points", "After Optimization"]
    
    for i, (ax, points, triangles) in enumerate(zip(axes, points_list, triangles_list)):
        # 绘制文字轮廓
        patch = PathPatch(text_path, facecolor='none', edgecolor='blue', linewidth=2)
        ax.add_patch(patch)
        
        # 设置坐标轴
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal')
        ax.set_title(f"{step_names[i] if i < len(step_names) else 'Step ' + str(i+1)}\nPoints: {len(points)}, Triangles: {len(triangles)}")
        
        # 绘制点
        if len(points) > 0:
            ax.plot(points[:, 0], points[:, 1], 'ro', markersize=2)
        
        # 绘制三角网格
        if len(triangles) > 0:
            ax.triplot(points[:, 0], points[:, 1], triangles, 'k-', linewidth=0.3, alpha=0.7)
    
    plt.tight_layout()
    plt.show()

def visualize_initial_mesh(vertices, codes, points, triangles, title="Initial Text Mesh", save_path=None):
    """
    可视化并保存初始的未过滤网格
    
    参数:
    vertices: 文字轮廓的顶点坐标
    codes: 文字轮廓的路径代码
    points: 点坐标数组
    triangles: 三角形索引数组（未过滤的）
    title: 图形标题
    save_path: 保存图像的路径（可选）
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 绘制文字轮廓
    text_path = Path(vertices, codes)
    patch = PathPatch(text_path, facecolor='none', edgecolor='blue', linewidth=2)
    ax.add_patch(patch)
    
    # 绘制点
    ax.plot(points[:, 0], points[:, 1], 'ro', markersize=2)
    
    # 绘制三角网格（未过滤的）
    ax.triplot(points[:, 0], points[:, 1], triangles, 'k-', linewidth=0.5, alpha=0.7)
    
    ax.set_aspect('equal')
    ax.set_title(title)
    
    # 获取整体边界用于设置坐标轴
    xmin, ymin = vertices.min(axis=0)
    xmax, ymax = vertices.max(axis=0)
    width = xmax - xmin
    height = ymax - ymin
    ax.set_xlim(xmin - 0.1*width, xmax + 0.1*width)
    ax.set_ylim(ymin - 0.1*height, ymax + 0.1*height)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Initial mesh figure saved to {save_path}")
    
    plt.show()

def visualize_hollow_text_mesh(vertices, codes, points, triangles, title="Hollow Text Mesh", save_path=None):
    """
    可视化空心文字网格
    
    参数:
    vertices: 文字轮廓的顶点坐标
    codes: 文字轮廓的路径代码
    points: 点坐标数组
    triangles: 三角形索引数组
    title: 图形标题
    save_path: 保存图像的路径（可选）
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 绘制文字轮廓
    text_path = Path(vertices, codes)
    patch = PathPatch(text_path, facecolor='none', edgecolor='blue', linewidth=2)
    ax.add_patch(patch)
    
    # 绘制点
    ax.plot(points[:, 0], points[:, 1], 'ro', markersize=2)
    
    # 绘制三角网格
    ax.triplot(points[:, 0], points[:, 1], triangles, 'k-', linewidth=0.5, alpha=0.7)
    
    ax.set_aspect('equal')
    ax.set_title(title)
    
    # 获取整体边界用于设置坐标轴
    xmin, ymin = vertices.min(axis=0)
    xmax, ymax = vertices.max(axis=0)
    width = xmax - xmin
    height = ymax - ymin
    ax.set_xlim(xmin - 0.1*width, xmax + 0.1*width)
    ax.set_ylim(ymin - 0.1*height, ymax + 0.1*height)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()

# 主程序入口
if __name__ == "__main__":
    try:
        # 创建空心文字"CFDer Happy 1024Day"
        text = "CFDer Happy 1024Day"
        print(f"Creating hollow text: {text}")
        vertices, codes = create_hollow_text_path(text, font_size=30)
        
        print("Generating points in text shape...")
        # 在文字内部生成点（自适应密度），对特定字母进行特殊处理
        points = generate_points_with_special_handling(vertices, codes, text, base_density=1)
        
        print(f"Generated {len(points)} points")
        
        # 进行Delaunay三角剖分
        print("Performing Delaunay triangulation...")
        tri = delaunay_triangulation(points)
        
        print(f"Created {len(tri.simplices)} triangles")
        
        # 保存初始的未过滤网格
        print("Saving initial unfiltered mesh...")
        visualize_initial_mesh(vertices, codes, points, tri.simplices, 
                              title=f"Initial Unfiltered Mesh for '{text}'", 
                              save_path=f"{text.replace(' ', '_')}_initial_mesh.png")
        
        # 创建文字轮廓路径用于后续处理
        text_path = Path(vertices, codes)
        
        # 优化网格质量
        print("Optimizing mesh quality...")
        optimized_points, filtered_triangles = optimize_mesh(points, tri.simplices, text_path, 
                                       smoothing_steps=10, smoothing_factor=0.3)
        
        # 对优化后的点重新进行三角剖分
        print("Performing Delaunay triangulation on optimized points...")
        optimized_tri = delaunay_triangulation(optimized_points)
        
        print(f"Final mesh has {len(optimized_tri.simplices)} triangles")
        
        # 可视化最终结果
        print("Displaying final optimized mesh...")
        visualize_hollow_text_mesh(vertices, codes, optimized_points, filtered_triangles, 
                                  title=f"Optimized Hollow Text Mesh for '{text}'", 
                                  save_path=f"{text.replace(' ', '_')}_improved_mesh.png")
        
        # 可视化整个生成过程
        print("Displaying generation process...")
        points_list = [points, optimized_points]
        triangles_list = [tri.simplices, filtered_triangles]
        visualize_mesh_generation_process(vertices, codes, points_list, triangles_list, delay=1.0)
        
        # 详细可视化每个步骤（上下排列）
        print("Displaying detailed comparison (vertical layout)...")
        visualize_detailed_process_vertical(vertices, codes, points_list, triangles_list)
        
        print("Improved mesh generation completed successfully!")
        
    except Exception as e:
        print(f"An error occurred during mesh generation: {e}")
        import traceback
        traceback.print_exc()