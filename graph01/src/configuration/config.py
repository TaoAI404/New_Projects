# 配置项目根目录、模型、标签等
# 严格按尚硅谷电商图谱V1.1.0文档编写，变量名/路径拼接/配置项完全匹配文档
import os
from pathlib import Path

# ===================== 基础目录配置（核心修正：按文档process.py路径拼接逻辑定义）=====================
# 项目根目录：graph/ （src/的上级目录，因本文件在src/下，parent=src，再parent=graph根目录）
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
# 数据根目录：graph/data/ （根据项目结构，data文件夹位于项目根目录下）
DATA_DIR = ROOT_DIR / "data"
# 模型检查点目录：graph/checkpoint/ （文档train.py中为 config.CHECKPOINT_DIR / 'ner'）
CHECKPOINT_DIR = ROOT_DIR / "checkpoint"
# 训练日志目录：graph/logs/ （文档train.py中为 config.LOG_DIR / 'ner'）
LOG_DIR = ROOT_DIR / "logs"
# 智能客服静态资源目录（文档web/app.py中用到 config.WEB_STATIC_DIR）
WEB_STATIC_DIR = ROOT_DIR / "src" / "web" / "static"

# ===================== NER模型配置（完全匹配文档3.2节）=====================
# NER预训练模型：bert-base-chinese（文档3.2.1明确说明基于该模型实现Tag抽取）
NER_MODEL = "bert-base-chinese"
# BIO标签（文档process.py/train.py中均使用B/I/O，文档3.2.3明确标注法）
LABELS = ["B", "I", "O"]

# ===================== 数据库配置（完全匹配文档4.1节，后续知识图谱构建必需）=====================
# MySQL配置（文档datasync/utils.py中 MysqlReader 调用 config.MYSQL_CONFIG）
MYSQL_CONFIG = {
    "host": "localhost",  # 本地MySQL，默认地址
    "port": 3306,         # MySQL默认端口
    "user": "root",       # 替换为你的MySQL用户名
    "password": "2718684668",  # 替换为你的MySQL密码
    "database": "gmall",  # 文档2.2节创建的数据库名，固定
    "charset": "utf8mb4"  # 匹配文档创建数据库的字符集
}

# Neo4j配置（文档datasync/utils.py中 Neo4jWriter 调用 config.NEO4J_CONFIG）
NEO4J_CONFIG = {
    "uri": "bolt://localhost:7687",  # Neo4j默认Bolt协议地址
    "user": "neo4j",                 # Neo4j默认用户名
    "password": "2718684668"      # 替换为你安装Neo4j时设置的密码
}

# ===================== 大模型配置（文档5.3节智能客服必需）=====================
# DeepSeek API密钥（文档web/service.py中 ChatDeepSeek 调用 config.DEEPSEEK_API_KEY）
DEEPSEEK_API_KEY = "你的DeepSeek_API_KEY"  # 前往DeepSeek官网申请，免费/付费均可