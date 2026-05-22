# 基于 RAG 的科研/技术文档智能问答系统

## 项目简介

本项目面向科研论文和技术文档阅读场景，基于 LangChain 构建本地 RAG 文档问答系统。系统支持 PDF 文档加载、文本切分、向量化检索、FAISS 本地向量库构建以及基于大模型的问答生成。

## 技术栈

- Python
- LangChain
- PyMuPDF
- FAISS
- 智谱 GLM-4-Flash
- 智谱 embedding-2
- python-dotenv

## 核心流程

1. 加载 PDF 文档
2. 切分文本块
3. 调用 embedding 模型生成向量
4. 构建 FAISS 本地向量库
5. 用户输入问题
6. 检索 TopK 相关片段
7. 拼接 Prompt
8. 调用大模型生成回答


## 本地运行
```bash
pip install -r requirements.txt
```
命令行版本：
```bash
python main.py
```
网页 Demo 版本：
```bash
streamlit run app.py
```
## Demo 截图
![Demo截图](assets/demo_screenshot.png)