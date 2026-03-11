#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
电商图谱项目主入口文件
使用方式:
    python main.py ner_process    # 处理 NER 数据集
    python main.py ner_train      # 训练 NER 模型
    python main.py ner_eval       # 评估 NER 模型
    python main.py ner_predict    # 使用 NER 模型预测
    python main.py table_sync     # 同步数据库表到 Neo4j
    python main.py text_sync      # 同步文本描述到 Neo4j
    python main.py create_index   # 创建 Neo4j 索引
    python main.py web            # 启动 Web 服务
"""

import argparse
import sys
from pathlib import Path

# 确保 src 目录在 Python 路径中
sys.path.insert(0, str(Path(__file__).parent))


def run_ner_process():
    """处理 NER 数据集"""
    from models.ner.process import process
    print("=" * 50)
    print("开始处理 NER 数据集...")
    print("=" * 50)
    process()
    print("NER 数据集处理完成!")


def run_ner_train():
    """训练 NER 模型"""
    print("=" * 50)
    print("开始训练 NER 模型...")
    print("=" * 50)
    from models.ner import train  # train.py 会在导入时自动执行训练代码
    print("NER 模型训练完成!")


def run_ner_eval():
    """评估 NER 模型"""
    print("=" * 50)
    print("开始评估 NER 模型...")
    print("=" * 50)
    from models.ner import eval  # eval.py 会在导入时自动执行评估代码
    print("NER 模型评估完成!")


def run_ner_predict():
    """使用 NER 模型预测"""
    print("=" * 50)
    print("开始使用 NER 模型预测...")
    print("=" * 50)
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    from configuration import config
    from models.ner.predict import Predictor
    
    # 加载模型和分词器
    model = AutoModelForTokenClassification.from_pretrained(
        str(config.CHECKPOINT_DIR / 'ner' / 'best_model')
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(config.CHECKPOINT_DIR / 'ner' / 'best_model')
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    predictor = Predictor(model, tokenizer, device)
    
    # 测试输入
    inputs = [
        "2018 秋冬季新款韩版平底高帮鞋女休闲二棉鞋加绒运动厚底高邦鞋潮",
        "麦德龙德国进口双心多维叶黄素护眼营养软胶囊 30 粒 x3 盒眼干涩"
    ]
    
    # 执行预测
    results = predictor.extract(inputs)
    
    # 打印结果
    for text, entities in zip(inputs, results):
        print(f"\n文本：{text}")
        print(f"抽取的实体：{entities}")
    
    print("\nNER 模型预测完成!")


def run_table_sync():
    """同步数据库表到 Neo4j"""
    print("=" * 50)
    print("开始同步数据库表到 Neo4j...")
    print("=" * 50)
    from datasync.table_sync import TableSynchronizer
    
    synchronizer = TableSynchronizer()
    
    # 同步分类系统
    print("同步分类系统...")
    synchronizer.sync_base_category1()
    synchronizer.sync_base_category2()
    synchronizer.sync_base_category3()
    synchronizer.sync_category1_category2()
    synchronizer.sync_category2_category3()
    
    # 同步属性系统
    print("同步属性系统...")
    synchronizer.sync_base_attr()
    synchronizer.sync_base_attr_category()
    synchronizer.sync_base_attr_value()
    synchronizer.sync_base_attr_value_attr()
    
    # 同步 SPU
    print("同步 SPU...")
    synchronizer.sync_spu()
    synchronizer.sync_spu_category3()
    
    # 同步销售属性
    print("同步销售属性...")
    synchronizer.sync_sale_attr()
    synchronizer.sync_sale_attr_spu()
    
    # 同步销售属性值
    print("同步销售属性值...")
    synchronizer.sync_sale_attr_value()
    synchronizer.sync_sale_attr_value_attr()
    
    # 同步 SKU
    print("同步 SKU...")
    synchronizer.sync_sku()
    synchronizer.sync_sku_spu()
    synchronizer.sync_sku_base_attr_value()
    synchronizer.sync_sku_sale_attr_value()
    
    # 同步品牌
    print("同步品牌...")
    synchronizer.sync_base_trademark()
    synchronizer.sync_base_trademark_spu()
    
    print("数据库表同步完成!")


def run_text_sync():
    """同步文本描述到 Neo4j"""
    print("=" * 50)
    print("开始同步文本描述到 Neo4j...")
    print("=" * 50)
    from datasync.text_sync import TextSynchronizer
    
    synchronizer = TextSynchronizer()
    synchronizer.sync_spu_desc()
    
    print("文本描述同步完成!")


def run_create_index():
    """创建 Neo4j 索引"""
    print("=" * 50)
    print("开始创建 Neo4j 索引...")
    print("=" * 50)
    from langchain_huggingface import HuggingFaceEmbeddings
    from datasync.utils import Neo4jWriter
    from web.utils import (
        create_full_text_index,
        create_embedding_index,
        drop_all_indexes
    )
    
    # 初始化 Neo4j 连接
    graph = Neo4jWriter().neo4j_driver
    
    # 删除所有现有索引
    print("删除现有索引...")
    drop_all_indexes(graph)
    
    # 创建全文索引
    print("创建全文索引...")
    create_full_text_index(graph, "spu_full_text_index", "SPU", "name")
    create_full_text_index(graph, "trademark_full_text_index", "BaseTrademark", "name")
    create_full_text_index(graph, "category3_full_text_index", "Category3", "name")
    create_full_text_index(graph, "category2_full_text_index", "Category2", "name")
    create_full_text_index(graph, "category1_full_text_index", "Category1", "name")
    
    # 创建 embedding 模型
    print("加载 embedding 模型...")
    model_name = "BAAI/bge-small-zh-v1.5"
    model_kwargs = {"device": "cpu"}
    encode_kwargs = {"normalize_embeddings": True}
    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name, model_kwargs=model_kwargs, encode_kwargs=encode_kwargs
    )
    
    # 创建向量索引
    print("创建向量索引...")
    create_embedding_index(graph, "spu_embedding_index", "SPU", "name", "embedding", embedding_model, 512)
    create_embedding_index(graph, "trademark_embedding_index", "BaseTrademark", "name", "embedding", embedding_model, 512)
    create_embedding_index(graph, "category3_embedding_index", "Category3", "name", "embedding", embedding_model, 512)
    create_embedding_index(graph, "category2_embedding_index", "Category2", "name", "embedding", embedding_model, 512)
    create_embedding_index(graph, "category1_embedding_index", "Category1", "name", "embedding", embedding_model, 512)
    
    print("Neo4j 索引创建完成!")


def run_web():
    """启动 Web 服务"""
    print("=" * 50)
    print("启动 Web 服务...")
    print("=" * 50)
    import uvicorn
    from configuration import config
    
    uvicorn.run(
        'web.app:app',
        host='0.0.0.0',
        port=8000
    )


def main():
    """主函数：解析命令行参数并执行相应命令"""
    parser = argparse.ArgumentParser(
        description='电商图谱项目主入口',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python main.py ner_process    # 处理 NER 数据集
  python main.py ner_train      # 训练 NER 模型
  python main.py ner_eval       # 评估 NER 模型
  python main.py ner_predict    # 使用 NER 模型预测
  python main.py table_sync     # 同步数据库表到 Neo4j
  python main.py text_sync      # 同步文本描述到 Neo4j
  python main.py create_index   # 创建 Neo4j 索引
  python main.py web            # 启动 Web 服务
        """
    )
    
    parser.add_argument(
        'command',
        type=str,
        choices=[
            'ner_process',
            'ner_train',
            'ner_eval',
            'ner_predict',
            'table_sync',
            'text_sync',
            'create_index',
            'web'
        ],
        help='要执行的命令'
    )
    
    args = parser.parse_args()
    
    # 命令映射
    commands = {
        'ner_process': run_ner_process,
        'ner_train': run_ner_train,
        'ner_eval': run_ner_eval,
        'ner_predict': run_ner_predict,
        'table_sync': run_table_sync,
        'text_sync': run_text_sync,
        'create_index': run_create_index,
        'web': run_web
    }
    
    # 执行命令
    try:
        commands[args.command]()
    except KeyboardInterrupt:
        print("\n\n程序已中断!")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] 执行失败：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
