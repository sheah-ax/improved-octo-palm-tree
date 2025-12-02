from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from app.rag.vectorstore import get_vectorstore
import chromadb
from app.config import settings
from langchain_community.embeddings import DashScopeEmbeddings
import os  # 确保 os 导入

# 清除所有代理环境变量
proxy_vars = ['all_proxy', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']
for var in proxy_vars:
    os.environ.pop(var, None)  # 使用pop并设置默认值None，避免变量不存在时报错


def get_llm():
    """获取 DashScope LLM 实例 (通过 ChatOpenAI 兼容模式)"""

    # 强制设置 OPENAI_API_KEY，避免运行时错误
    if settings.dashscope_api_key:
        os.environ["OPENAI_API_KEY"] = settings.dashscope_api_key

    return ChatOpenAI(
        model=settings.llm_model_name,  # 使用 qwen-max
        # 🚨 移除 api_key 参数
        base_url=settings.llm_base_url,  # DashScope 兼容模式 URL
        temperature=0.3,
        streaming=True,
        max_tokens=2048
    )


def get_embeddings():
    """获取阿里云 DashScope 嵌入模型实例"""

    # 强制设置 DASHSCOPE_API_KEY 环境变量
    if settings.dashscope_api_key and not os.getenv("DASHSCOPE_API_KEY"):
        os.environ["DASHSCOPE_API_KEY"] = settings.dashscope_api_key

    return DashScopeEmbeddings(
        model="text-embedding-v1",  # DashScope 推荐的文本嵌入模型
        # 🚨 移除 api_key 参数
    )

from langchain_chroma import Chroma

def get_vs():
    """获取向量存储实例"""
    vs = get_vectorstore(get_embeddings())  # get_vectorstore 返回向量存储实例
    if not isinstance(vs, Chroma):
        raise TypeError("Expected a Chroma instance, but got: " + str(type(vs)))
    return vs


def test_chroma_connection():
    """尝试连接 ChromaDB 并获取版本信息，测试服务是否健康。"""
    try:
        # 使用配置中的主机和端口创建客户端
        client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port
        )

        # 调用 client.heartbeat() 或 client.version()
        # client.heartbeat() 通常是更轻量的健康检查
        heartbeat_result = client.heartbeat()

        # 如果能成功获取版本信息，说明连接正常
        print(f"✅ ChromaDB 服务连接成功！")
        # 打印心跳结果，通常是时间戳
        print(f"   心跳响应: {heartbeat_result}")

    except Exception as e:
        print(f"❌ ChromaDB 服务连接失败！")
        print(f"   错误信息: {e}")
        print(
            f"   请检查 Chroma 服务是否已启动，以及主机/端口 ({settings.chroma_host}:{settings.chroma_port}) 是否正确。")
        # 可以在连接失败时主动退出程序，避免阻塞
        # import sys
        # sys.exit(1)


if __name__ == '__main__':
    # ... (原有代码)

    print('--- ChromaDB 连接测试 ---')
    test_chroma_connection()  # 新增：运行连接测试
    print('-------------------------')

    print('--------------')
    # get_vs() 内部会再次尝试连接，如果上一步失败，这一步也会失败
    print(get_vs())
    print('--------------')

    print("所有依赖项初始化和打印完成，程序准备退出。")  # 新增：明确结束标志



