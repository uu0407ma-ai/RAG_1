# RAG项目

## 环境配置

```bash
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境
source .venv/bin/activate  # Linux/Mac
# 或
# .venv\Scripts\activate  # Windows

# 更新pip
pip install --upgrade pip

# 安装依赖
pip install -r requirements.txt
```

## 运行应用

```bash
python main1.py
```

## 脚本说明

### 检索增强生成 (RAG) 脚本

- **main1.py**: 基础RAG示例，使用固定的示例文档实现检索增强生成问答。演示了如何使用M3E模型进行向量化，FAISS进行检索，大模型生成答案的基本流程。

- **main2.py**: 改进版RAG，引入了文档分块功能，通过滑动窗口确保上下文连贯性。可更好地处理较长文档，提高检索准确性。

- **main3.py**: 高级RAG，支持从文件系统加载多种格式文档(TXT/PDF/DOCX/Excel等)，实现完整的RAG知识库问答系统。

### 工具脚本

- **file_utils.py**: 文件处理工具库，支持读取多种格式文档(TXT/PDF/DOCX/MD/Excel)，提供文本清理和文档管理功能。

- **fastapi_demo.py**: FastAPI Web框架演示，可用于将RAG系统包装为Web服务API。

- **ai_test.py**: 简单的大模型API调用示例，用于测试模型连接和基本对话功能。

## 开发工具

### SQLite工具
推荐使用 Navicat Premium Lite（免费版）  
下载地址：https://www.navicat.com.cn/download/navicat-premium-lite
