import os

def find_missing_files(directory_path, file_prefix="intermediate_inputs_", file_suffix=".pt", start_index=0, end_index=None):
    """
    查找指定目录下，特定序列文件中缺失的文件。

    参数:
        directory_path (str): 要检查的目录路径。
        file_prefix (str): 文件名前缀，默认为 'intermediate_inputs_'。
        file_suffix (str): 文件名后缀（扩展名），默认为 '.pt'。
        start_index (int): 序列起始编号，默认为 0。
        end_index (int, optional): 序列预期结束编号。如果为 None，则尝试自动推断。默认为 None。
    """

    print(f"正在扫描目录: {directory_path}")
    
    # 获取目录下所有实际存在的文件
    try:
        all_files = set(os.listdir(directory_path))
    except FileNotFoundError:
        print(f"错误：目录 '{directory_path}' 不存在。")
        return
    except PermissionError:
        print(f"错误：没有权限访问目录 '{directory_path}'。")
        return

    # 如果未提供结束编号，尝试自动推断：查找实际存在的最大编号
    if end_index is None:
        max_found_index = -1
        for filename in all_files:
            if filename.startswith(file_prefix) and filename.endswith(file_suffix):
                # 提取文件名中的数字部分
                middle_part = filename[len(file_prefix):-len(file_suffix)]
                if middle_part.isdigit(): # 确保中间是数字
                    index_val = int(middle_part)
                    if index_val > max_found_index:
                        max_found_index = index_val
        end_index = max_found_index if max_found_index != -1 else start_index
        print(f"自动推断的文件编号范围: {start_index} 到 {end_index}")

    # 生成期望的文件名集合
    expected_files = set()
    for i in range(start_index, end_index + 1):
        expected_filename = f"{file_prefix}{i}{file_suffix}"
        expected_files.add(expected_filename)

    # 找出期望存在但实际不存在的文件（即缺失的文件）
    missing_files = sorted(expected_files - all_files, 
                          key=lambda x: int(x[len(file_prefix):-len(file_suffix)]) if x[len(file_prefix):-len(file_suffix)].isdigit() else -1)

    # 输出结果
    if missing_files:
        print("\n❌ 以下文件缺失:")
        for miss_file in missing_files:
            print(f"  {miss_file}")
        print(f"总计缺失文件: {len(missing_files)} 个")
    else:
        print(f"\n✅ 在编号 {start_index} 到 {end_index} 的范围内，未发现缺失文件。")

# ********** 使用方法 **********
# 只需修改下面这行代码中的路径和参数即可

if __name__ == "__main__":
    # 请将 '/path/to/your/directory' 替换为您的实际目录路径
    your_directory = "/data/lishuaibing/Qwen3-Omni/dump_data_VideoChatGPT_tmp/" 
    
    # 调用函数，您可以修改这些参数来匹配您的文件模式
    find_missing_files(
        directory_path=your_directory,
        file_prefix="intermediate_inputs_", # 您的文件名前缀
        file_suffix=".pt",                  # 您的文件扩展名
        start_index=0,                       # 您预期的起始编号
        end_index=1000                         # 您预期的结束编号（如果不知道，设为 None 尝试自动推断）
    )