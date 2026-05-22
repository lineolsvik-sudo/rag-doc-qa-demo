from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv
from pathlib import Path
import streamlit as st
import tempfile
import os


st.set_page_config(
    page_title="科研/技术文档智能问答系统",
    layout="wide"
)

st.title("基于 RAG 的科研/技术文档智能问答系统")
st.caption("支持 PDF 文档解析、向量检索、上下文增强问答与引用片段展示")


BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"


def get_api_key():
    load_dotenv()

    api_key = os.getenv("ZHIPU_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["ZHIPU_API_KEY"]
        except Exception:
            api_key = None

    return api_key


@st.cache_resource
def get_models(api_key):
    llm = ChatOpenAI(
        model="glm-4-flash",
        temperature=0.1,
        api_key=api_key,
        base_url=BASE_URL,
        timeout=180,
        max_retries=1,
        max_tokens=512
    )

    embeddings = OpenAIEmbeddings(
        model="embedding-2",
        api_key=api_key,
        base_url=BASE_URL,
        chunk_size=4,
        timeout=180,
        max_retries=3
    )

    return llm, embeddings


def load_and_split_pdf(pdf_path):
    loader = PyMuPDFLoader(str(pdf_path))
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )

    return text_splitter.split_documents(docs)


def build_vectorstore(splits, embeddings):
    return FAISS.from_documents(
        documents=splits,
        embedding=embeddings
    )


def answer_question(question, retriever, llm):
    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(
        [
            f"【片段{i + 1}】\n{doc.page_content[:1000]}"
            for i, doc in enumerate(retrieved_docs)
        ]
    )

    prompt_text = f"""
请只根据下面的上下文回答问题。
如果上下文中没有相关答案，请回答：根据当前文档无法确定。
回答要简洁，不要编造。

上下文：
{context}

问题：
{question}
"""

    result = llm.invoke(prompt_text)

    return result.content, retrieved_docs


api_key = get_api_key()

if not api_key:
    st.error("未检测到 ZHIPU_API_KEY。请在本地 .env 或云端 Secrets 中配置。")
    st.stop()


llm, embeddings = get_models(api_key)


with st.sidebar:
    st.header("文档设置")

    uploaded_file = st.file_uploader(
        "上传 PDF 文档",
        type=["pdf"]
    )

    k = st.slider(
        "检索片段数量 TopK",
        min_value=1,
        max_value=5,
        value=3
    )

    if st.button("清空当前知识库"):
        st.session_state.clear()
        st.success("已清空。")


if uploaded_file is not None:
    if "vectorstore" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
        with st.spinner("正在解析 PDF 并构建向量库，首次运行会稍慢..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_path = tmp_file.name

            splits = load_and_split_pdf(tmp_path)
            vectorstore = build_vectorstore(splits, embeddings)

            st.session_state["vectorstore"] = vectorstore
            st.session_state["splits_count"] = len(splits)
            st.session_state["file_name"] = uploaded_file.name

        st.success(f"文档处理完成：{uploaded_file.name}，共切分为 {st.session_state['splits_count']} 个文本块。")

    retriever = st.session_state["vectorstore"].as_retriever(
        search_kwargs={"k": k}
    )

    st.subheader("文档问答")

    question = st.text_input(
        "请输入问题",
        placeholder="例如：文中提到的载噪比门限是多少？"
    )

    if st.button("开始问答") and question:
        with st.spinner("正在检索文档并生成回答..."):
            try:
                answer, docs = answer_question(question, retriever, llm)

                st.markdown("### 回答")
                st.write(answer)

                st.markdown("### 检索到的引用片段")
                for i, doc in enumerate(docs, start=1):
                    page = doc.metadata.get("page", "未知页码")
                    with st.expander(f"片段 {i}｜页码：{page}"):
                        st.write(doc.page_content[:1200])

            except Exception as e:
                st.error("程序运行出错")
                st.write(type(e))
                st.write(e)

else:
    st.info("请先在左侧上传 PDF 文档。")