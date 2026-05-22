# 导入 LangChain 组件
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv
from pathlib import Path
import os


print("--- 启动本地 RAG 科研文档问答系统 ---")

# =========================
# 0. 基础配置
# =========================

BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "paper.pdf"
INDEX_PATH = BASE_DIR / "faiss_index"
ENV_PATH = BASE_DIR / ".env"

# 读取 .env
load_dotenv(dotenv_path=ENV_PATH)

MY_API_KEY = os.getenv("ZHIPU_API_KEY")
BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"

print("当前项目目录：", BASE_DIR)
print("是否找到 .env：", ENV_PATH.exists())
print("是否读取到 API Key：", bool(MY_API_KEY))

if not MY_API_KEY:
    raise ValueError(
        "未检测到 ZHIPU_API_KEY。请确认项目根目录下有 .env 文件，"
        "并且内容为：ZHIPU_API_KEY=你的智谱API_KEY"
    )

if not PDF_PATH.exists():
    raise FileNotFoundError(
        f"未找到 paper.pdf，请确认 paper.pdf 和 main.py 在同一级目录下。\n当前查找路径：{PDF_PATH}"
    )


# =========================
# 1. 加载并切分 PDF
# =========================

print("\n[1/4] 正在使用 LangChain 加载并切分文档...")

loader = PyMuPDFLoader(str(PDF_PATH))
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

splits = text_splitter.split_documents(docs)

print(f"文档切分完成，共 {len(splits)} 个文本块。")


# =========================
# 2. 初始化模型
# =========================

print("\n[2/4] 正在初始化大模型与向量模型...")

llm = ChatOpenAI(
    model="glm-4-flash",
    temperature=0.1,
    api_key=MY_API_KEY,
    base_url=BASE_URL,
    timeout=180,
    max_retries=1,
    max_tokens=256
)

embeddings = OpenAIEmbeddings(
    model="embedding-2",
    api_key=MY_API_KEY,
    base_url=BASE_URL,
    chunk_size=4,
    timeout=180,
    max_retries=3
)


# =========================
# 3. 构建或加载 FAISS 向量库
# =========================

print("\n[3/4] 正在准备本地 FAISS 向量数据库...")

if INDEX_PATH.exists():
    print("检测到已有 FAISS 索引，正在从本地加载...")

    vectorstore = FAISS.load_local(
        str(INDEX_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("本地 FAISS 索引加载完成。")

else:
    print("未检测到 FAISS 索引，正在首次构建。第一次会比较慢...")

    try:
        vectorstore = FAISS.from_documents(
            documents=splits,
            embedding=embeddings
        )

        vectorstore.save_local(str(INDEX_PATH))

        print("FAISS 索引构建完成，并已保存到本地。")

    except Exception as e:
        print("\n构建 FAISS 向量数据库失败。")
        print("错误类型：", type(e))
        print("错误信息：", e)
        print("\n可能原因：")
        print("1. embedding API 请求超时")
        print("2. 智谱 API Key 无效或额度不足")
        print("3. 网络访问智谱 API 不稳定")
        print("4. chunk_size 设置不合适")
        raise


# 检索器：先用 k=1 保证稳定，后续可以改成 k=2 或 k=3
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


# =========================
# 4. 问答循环
# =========================

print("\n[4/4] RAG 系统初始化完成，可以开始提问。")
print("输入 q / quit / exit 可退出程序。")

while True:
    user_question = input("\n请输入你的问题：").strip()

    if user_question.lower() in ["q", "quit", "exit"]:
        print("已退出 RAG 系统。")
        break

    if not user_question:
        print("问题不能为空，请重新输入。")
        continue

    try:
        print("\n正在检索相关文档片段...")

        retrieved_docs = retriever.invoke(user_question)

        if not retrieved_docs:
            print("没有检索到相关文档片段。")
            continue

        # 只取每个片段前 600 字，避免上下文太长导致大模型超时
        context = "\n\n".join(
            [
                f"【片段{i + 1}】\n{doc.page_content[:600]}"
                for i, doc in enumerate(retrieved_docs)
            ]
        )

        print("\n检索到的上下文片段预览：")
        print(context[:500])

        prompt_text = f"""
请只根据下面的上下文回答问题。
如果上下文中没有相关答案，请回答：根据当前文档无法确定。
回答要简洁，不要编造。

上下文：
{context}

问题：
{user_question}
"""

        print("\n正在调用大模型生成回答...")

        result = llm.invoke(prompt_text)

        print("\n================ 最终回答 ================")
        print(result.content)

    except Exception as e:
        print("\n程序运行出错：")
        print("错误类型：", type(e))
        print("错误信息：", e)

        if "timed out" in str(e).lower():
            print("\n这是 API 请求超时。建议：")
            print("1. 稍后重试")
            print("2. 换网络或手机热点")
            print("3. 保持 retriever 的 k=1")
            print("4. 确认使用的是 glm-4-flash")




# # 导入 LangChain 的各种工业级组件
# from langchain_community.document_loaders import PyMuPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
# from langchain_community.vectorstores import FAISS
# #from langchain.chains import create_retrieval_chain
# #from langchain.chains.combine_documents import create_stuff_documents_chain
# from langchain_classic.chains import create_retrieval_chain
# from langchain_classic.chains.combine_documents import create_stuff_documents_chain
#
# from langchain_core.prompts import ChatPromptTemplate
# import os
# print("--- 启动企业级本地 RAG 系统 ---")
# # 专属 API Key
# MY_API_KEY = "bdf1580eca8f432684a80b8a51bab2d6.nbFgsWl95DZURD41"
# BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
# # 1. 智能文档加载与切块
# print("[1/4] 正在使用 LangChain 加载并智能切分文档...")
# loader = PyMuPDFLoader("paper.pdf")
# docs = loader.load()
# #text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
# text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
# splits = text_splitter.split_documents(docs)
# print(f"✅ 智能切分完成，共 {len(splits)} 个语义块。")
# # 2. 实例化大模型与向量模型
# #原来的语句  llm = ChatOpenAI(model="glm-4", temperature=0.1, api_key=MY_API_KEY, base_url=BASE_URL)
# # 为了避免运行超时
# llm = ChatOpenAI(
#     model="glm-4-flash",
#     temperature=0.1,
#     api_key=MY_API_KEY,
#     base_url=BASE_URL,
#     timeout=60,
#     max_retries=2
# )
# embeddings = OpenAIEmbeddings(
#     model="embedding-2",
#     api_key=MY_API_KEY,
#     base_url=BASE_URL,
#     chunk_size=1 # ⚠️ 核心破解：强制要求组件每次只发送 1 个文本块，绝不打包！
# )
# #embeddings = OpenAIEmbeddings(model="embedding-2", api_key=MY_API_KEY, base_url=BASE_URL, check_embedding_ctx_length=False)
# #embeddings = OpenAIEmbeddings(model="embedding-2", api_key=MY_API_KEY, base_url=BASE_URL)
# # 3. 构建本地 FAISS 高速向量数据库
# # print("[2/4] 正在构建本地 FAISS 向量数据库...")
# # vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
# INDEX_PATH = "faiss_index"
#
# print("[2/4] 正在准备本地 FAISS 向量数据库...")
#
# if os.path.exists(INDEX_PATH):
#     print("检测到已有 FAISS 索引，正在从本地加载...")
#
#     vectorstore = FAISS.load_local(
#         INDEX_PATH,
#         embeddings,
#         allow_dangerous_deserialization=True
#     )
#
#     print("本地 FAISS 索引加载完成。")
#
# else:
#     print("未检测到 FAISS 索引，正在首次构建，第一次会比较慢...")
#
#     vectorstore = FAISS.from_documents(
#         documents=splits,
#         embedding=embeddings
#     )
#
#     vectorstore.save_local(INDEX_PATH)
#
#     print("FAISS 索引构建完成，并已保存到本地。")
#
# retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
# # 4. 组装提问流水线
# print("[3/4] 正在组装大模型提问流水线...")
# system_prompt = (
#     "你是一个严谨的航天算法工程师。"
#     "请严格使用以下检索到的检索上下文（Context）来回答问题。"
#     "如果你不知道答案，就说你不知道，不要瞎编。"
#     "\n\n"
#     "上下文：\n{context}"
# )
# prompt = ChatPromptTemplate.from_messages([
#     ("system", system_prompt),
#     ("human", "{input}"),
# ])
# question_answer_chain = create_stuff_documents_chain(llm, prompt)
# rag_chain = create_retrieval_chain(retriever, question_answer_chain)
# # 5. 执行提问
# # user_question = "根据文献，在地月转移轨道和环月轨道上，星载接收机的载噪比门限设计为多少比较合适？"
# # #user_question = "GNSS卫星在偏航转向模式下的名义姿态是怎样的？"
# # print(f"\n[4/4] 接收问题：{user_question}")
# # print("流水线高速运转中...")
# # response = rag_chain.invoke({"input": user_question})
# # print("\n================ 最终精准回答 ================")
# # print(response["answer"])
# print("\nRAG 系统初始化完成，可以开始提问。")
# print("输入 q / quit / exit 可退出程序。")
#
# while True:
#     user_question = input("\n请输入你的问题：")
#
#     if user_question.lower() in ["q", "quit", "exit"]:
#         print("已退出 RAG 系统。")
#         break
#
#     print(f"\n[4/4] 接收问题：{user_question}")
#     print("流水线高速运转中...")
#
#     try:
#         response = rag_chain.invoke({"input": user_question})
#
#         print("\n================ 最终精准回答 ================")
#         print(response["answer"])
#
#     except Exception as e:
#         print("\n程序运行出错：")
#         print(type(e))
#         print(e)

