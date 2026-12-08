# -*- coding: utf-8 -*-
"""
编码器对比实验配置文件
用于控制baseline vs optimized编码器的切换
"""

# ============================================================================
# 实验配置
# ============================================================================

EXPERIMENT_CONFIG = {
    # 编码器模式: 'baseline' 或 'optimized'
    'encoder_mode': 'optimized',  # 对比实验：跑optimized

    # 实验输出目录
    'comparison_output_dir': 'experiments/encoder_comparison',

    # 训练配置
    'num_epochs': 30,  # 对比实验使用较少轮数以节省时间
    'batch_size': 32,
    'learning_rate': 0.001,

    # 优化编码器配置
    'optimized_encoder_config': {
        'embedding_dim': 32,
        'num_bins': 5,

        # 分箱边界（根据实际数据设置）
        'distance_bins': [0, 5, 10, 20, 50],  # 距离市中心（km）
        'accessibility_bins': [0, 50, 100, 150, 200],  # 交通通达度
        'ticket_bins': [0, 20, 50, 100, 200],  # 门票价格
        'duration_bins': [0, 1, 2, 4, 8]  # 游览时长（小时）
    },

    # 评估指标
    'metrics': [
        'test_loss',           # 测试损失（最重要）
        'train_loss',          # 训练损失
        'generalization_gap',  # 泛化差距
        'convergence_epoch',   # 收敛轮次
        'training_time',       # 训练时间
        'f1_score',           # F1分数
        'precision',          # 精确率
        'recall'              # 召回率
    ],

    # 是否保存模型
    'save_models': True,

    # 是否生成可视化
    'generate_plots': True
}


# ============================================================================
# 辅助函数
# ============================================================================

def get_encoder_mode():
    """获取当前编码器模式"""
    return EXPERIMENT_CONFIG['encoder_mode']


def set_encoder_mode(mode):
    """
    设置编码器模式

    Args:
        mode: 'baseline' 或 'optimized'
    """
    if mode not in ['baseline', 'optimized']:
        raise ValueError(f"Invalid encoder mode: {mode}. Must be 'baseline' or 'optimized'")

    EXPERIMENT_CONFIG['encoder_mode'] = mode
    print(f"编码器模式已切换为: {mode}")


def get_optimized_encoder_config():
    """获取优化编码器配置"""
    return EXPERIMENT_CONFIG['optimized_encoder_config']


def is_optimized_mode():
    """判断是否为优化模式"""
    return EXPERIMENT_CONFIG['encoder_mode'] == 'optimized'


# ============================================================================
# 实验运行函数
# ============================================================================

def run_comparison_experiment():
    """
    运行完整的编码器对比实验

    流程:
    1. 运行baseline实验
    2. 运行optimized实验
    3. 生成对比报告
    4. 根据结果决定是否切换默认模式
    """
    import sys
    import os
    from pathlib import Path

    # 添加项目根目录到路径
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))

    from src.utils.encoder_comparison_runner import EncoderComparisonRunner

    print("=" * 80)
    print("编码器对比实验")
    print("=" * 80)
    print(f"实验配置:")
    print(f"  训练轮数: {EXPERIMENT_CONFIG['num_epochs']}")
    print(f"  批次大小: {EXPERIMENT_CONFIG['batch_size']}")
    print(f"  学习率: {EXPERIMENT_CONFIG['learning_rate']}")
    print(f"  输出目录: {EXPERIMENT_CONFIG['comparison_output_dir']}")
    print("=" * 80)

    # 创建实验运行器
    runner = EncoderComparisonRunner(EXPERIMENT_CONFIG)

    # 运行对比实验
    results = runner.run()

    # 生成报告
    comparison = runner.generate_comparison_report()

    # 决策：是否切换默认模式
    if comparison['recommendation'] == 'optimized':
        print("\n" + "=" * 80)
        print("实验结论: 优化编码器性能更好")
        print("=" * 80)
        print(f"测试损失改善: {comparison['test_loss_improvement']:.2f}%")
        print(f"泛化能力改善: {comparison['generalization_improvement']:.2f}%")
        print("\n建议: 将默认编码器模式切换为 'optimized'")
        print("=" * 80)

        # 询问用户是否切换
        response = input("\n是否立即切换默认模式为optimized? (y/n): ")
        if response.lower() == 'y':
            set_encoder_mode('optimized')
            print("✓ 默认模式已切换为optimized")
        else:
            print("保持当前默认模式: baseline")
    else:
        print("\n" + "=" * 80)
        print("实验结论: Baseline编码器性能更好或相当")
        print("=" * 80)
        print("建议: 保持当前默认模式 'baseline'")
        print("=" * 80)

    return results, comparison


if __name__ == "__main__":
    # 运行对比实验
    run_comparison_experiment()
