import re
import matplotlib.pyplot as plt
import numpy as np

def analyze_training_log(log_file_path):
    """
    完整的日志分析函数：提取loss数据并绘制图表
    """
    print("开始分析训练日志...")
    
    # 提取数据
    loss_data = []
    iteration_count = 0
    
    try:
        with open(log_file_path, 'r', encoding='utf-8') as file:
            for line_num, line in enumerate(file, 1):
                # 匹配return sum_loss模式
                dict_loss_match = re.search(r"'loss':\s*(\d+\.\d+)", line)
                if dict_loss_match:
                    loss_value = float(dict_loss_match.group(1))
                    loss_data.append(loss_value)
                    iteration_count += 1
                    print(f"找到第 {iteration_count} 个字典loss值: {loss_value}")
                """sum_loss_match = re.search(r'res_sum_loss\s*==\s*(\d+\.\d+)', line)
                if sum_loss_match:
                    loss_value = float(sum_loss_match.group(1))
                    loss_data.append(loss_value)
                    iteration_count += 1"""
                
        print(f"分析完成！共处理 {line_num} 行，找到 {iteration_count} 个sum_loss数据点")
        
        if not loss_data:
            print("未找到任何sum_loss数据")
            return None
            
        return loss_data
        
    except Exception as e:
        print(f"处理日志时发生错误: {e}")
        return None

def create_comprehensive_plot(loss_data, label):
    """
    创建详细的loss分析图表
    """
    iterations = range(1, len(loss_data) + 1)
    
    # 子图1: 原始loss曲线
    plt.plot(iterations, loss_data, 'b-', linewidth=2, label=label)
    plt.xlabel('iteration')
    plt.ylabel('Loss Value')
    plt.title('Sum Loss Line')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('detailed_loss_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 显示详细统计信息
    display_statistics(loss_data)

# def create_comprehensive_plot2(loss_data1, label1, loss_data2, label2, loss_data3, label3, loss_data4, label4, loss_data5, label5, loss_data6, label6, loss_data, label):
def create_comprehensive_plot2(loss_data1, label1, loss_data2, label2, loss_data3, label3, loss_data4, label4):
    """
    创建详细的loss分析图表
    """
    iterations = range(1, len(loss_data1) + 1)
    
    # 子图1: 原始loss曲线
    plt.plot(iterations, loss_data1, 'r-', linewidth=2, label=label1)
    plt.plot(iterations, loss_data2, 'g-', linewidth=2, label=label2)
    plt.plot(iterations, loss_data3, 'p-', linewidth=2, label=label3)
    plt.plot(iterations, loss_data4, 'b-', linewidth=2, label=label4)
    # plt.plot(iterations, loss_data5, 'r--', linewidth=2, label=label5)
    # plt.plot(iterations, loss_data6, 'g--', linewidth=2, label=label6)
    # plt.plot(iterations, loss_data, 'b-', linewidth=2, label=label)
    plt.xlabel('iteration')
    plt.ylabel('Loss Value')
    plt.title('Sum Loss Line')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('detailed_loss_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 显示详细统计信息
    display_statistics(loss_data1)

def display_statistics(loss_data):
    """
    显示详细的统计信息
    """
    stats = {
        '数据点数': len(loss_data),
        '最小值': f"{min(loss_data):.6f}",
        '最大值': f"{max(loss_data):.6f}", 
        '平均值': f"{np.mean(loss_data):.6f}",
        '标准差': f"{np.std(loss_data):.6f}",
        '最终值': f"{loss_data[-1]:.6f}",
        '变化幅度': f"{(max(loss_data) - min(loss_data)) / min(loss_data) * 100:.2f}%"
    }
    
    print("\n" + "="*50)
    print("Loss数据统计信息")
    print("="*50)
    for key, value in stats.items():
        print(f"{key}: {value}")

# 主程序
if __name__ == "__main__":
    log_file1 = "train_1e-4.log"  # 请修改为您的实际文件路径
    loss_values1 = analyze_training_log(log_file1)
    print('loss_values1 : {}, type : {}'.format(loss_values1, type(loss_values1)))
    all_loss_values1 = loss_values1

    log_file2 = "train_5e-4.log"  # 请修改为您的实际文件路径
    loss_values2 = analyze_training_log(log_file2)
    print('loss_values2 : {}, type : {}'.format(loss_values2, type(loss_values2)))
    all_loss_values2 = loss_values2

    log_file3 = "train_1e-5.log"  # 请修改为您的实际文件路径
    loss_values3 = analyze_training_log(log_file3)
    print('loss_values3 : {}, type : {}'.format(loss_values3, type(loss_values3)))
    all_loss_values3 = loss_values3

    log_file4 = "train_5e-5.log"  # 请修改为您的实际文件路径
    loss_values4 = analyze_training_log(log_file4)
    print('loss_values4 : {}, type : {}'.format(loss_values4, type(loss_values4)))
    all_loss_values4 = loss_values4

    # create_comprehensive_plot(all_loss_values)
    # ---------------------------------------------------------------------------- #
    
    create_comprehensive_plot2(all_loss_values1, '1e-4', all_loss_values2, '5e-4', all_loss_values3, '1e-5', all_loss_values3, '5e-5')



    