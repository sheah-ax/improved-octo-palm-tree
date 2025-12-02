from pydantic import BaseModel
from dotenv import load_dotenv
import os

# 加载 .env 文件中的环境变量
load_dotenv()

class Settings(BaseModel):
    # 阿里云 DashScope 配置
    dashscope_api_key: str = os.getenv("DASHSCOPE_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "") # 用于 ChatOpenAI 自动发现

    # 使用统一的 Base URL 和模型名称
    llm_base_url: str = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    llm_model_name: str = os.getenv("LLM_MODEL_NAME", "qwen-max")

    # ChromaDB 配置 (保持不变)
    chroma_dir: str = os.getenv("CHROMA_DIR", "./data/chroma")
    chroma_host: str = os.getenv("CHROMA_HOST", "localhost")
    chroma_port: int = int(os.getenv("CHROMA_PORT", "8000"))
    collection_name: str = os.getenv("COLLECTION_NAME", "knowledge_base")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))

settings = Settings()
