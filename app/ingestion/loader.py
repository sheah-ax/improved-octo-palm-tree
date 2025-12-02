# 4. app/ingestion/loader.py
# 下面的代码从一个目录下递归加载各种文档文件pdf/docx/doc/md/txt等，将它们读成LangChain的 Document对象列表。然后用RecursiveCharacterTextSplitter把这些文档按在settings里配置的
# chunk_size和chunk_overlap切成小块，方便后面做向量化/检索。
#
# chunk表示切出来的一小块文本。
#
# chunk_size是每个文本块的最大长度（按字符数算）。
# 块太大:
# 	向量长度大，embedding变慢、占空间
# 	模型一次看太多文本，反而不精细
# 块太小:
# 	语义被切碎，一块的信息太少
# 	需要更多块才能覆盖同一篇文档
#
# 典型取值512~1500字符，如果要语义更完整1000左右比较常见
# 如果文档都特别长想加速处理可以用1500–2000
#
# chunk_overlap是相邻两个chunk之间的重叠字符数。
# 比如chunk_size = 1000，chunk_overlap = 200
#
# 切出来是这样的
# 第1块：0 ~ 999
# 第2块：800 ~ 1799
# 第3块：1600 ~ 2599
#
# 为什么要重叠？
# 文本语义经常跨chunk，比如：段落结尾一句话 + 下一段开头一起才好理解
# 如果没有重叠，检索某些句子时，可能刚好被切开，导致模型missing context
# 有重叠可以让模型在任意块里都看到一部分上下文
#
# 一般是chunk_size的 10%～30%
# 如果取值太大如800会：增加很多重复内容、向量库变大，检索变慢

from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from pypdf import PdfReader
import docx
from app.config import settings
import re
import fitz

def clean_text(text: str) -> str:
    """清理文本中的无效字符"""
    cleaned_text = re.sub(r'■■■■+', '', text)
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    if not cleaned_text:
        print(f"Empty text after cleaning. Original: {text[:100]}")  # 打印清理前的前100个字符
    return cleaned_text


def load_pdf(path: Path) -> List[Document]:
    """使用 PyMuPDF 加载PDF文件"""
    doc = fitz.open(str(path))
    docs = []
    for i in range(len(doc)):
        page = doc.load_page(i)
        text = page.get_text("text")
        cleaned_text = clean_text(text)  # 清理文本中的无效字符
        if cleaned_text:
            docs.append(Document(
                page_content=cleaned_text,
                metadata={"source": str(path), "page": i+1}
            ))
    return docs

def load_docx(path: Path) -> List[Document]:
    """加载 DOCX 文件并清理内容"""
    d = docx.Document(str(path))
    text = "\n".join(p.text for p in d.paragraphs if p.text.strip())
    cleaned_text = clean_text(text)  # 清理文本中的无效字符
    if cleaned_text:  # 仅在有有效内容时返回文档
        return [Document(page_content=cleaned_text, metadata={"source": str(path)})]
    return []


def load_docs(dir_path: str) -> List[Document]:
    p = Path(dir_path)
    docs: List[Document] = []
    for f in p.rglob("*"):
        print(f"正在处理文件: {f}")
        if f.suffix.lower() == ".pdf":
            docs.extend(load_pdf(f))
        elif f.suffix.lower() in [".docx", ".doc"]:
            docs.extend(load_docx(f))
        elif f.suffix.lower() in [".md", ".txt"]:
            content = f.read_text(encoding="utf-8")
            if content.strip():  # 仅在文件内容不为空时添加
                docs.append(Document(page_content=content,
                                     metadata={"source": str(f)}))
    return docs


def split_docs(docs: List[Document]) -> List[Document]:
    valid_docs = [doc for doc in docs if isinstance(doc.page_content, str) and doc.page_content.strip()]
    if not valid_docs:
        print("Warning: No valid documents found after cleaning.")
    else:
        print(f"Valid documents: {len(valid_docs)}")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap
    )
    return splitter.split_documents(valid_docs)

# def load_docs(dir_path: str) -> List[Document]:
#     p = Path(dir_path)
#     docs: List[Document] = []
#
#     # 🌟 新增：打印目录是否存在
#     print(f"Attempting to load documents from directory: {p.resolve()}")
#     if not p.is_dir():
#         print(f"Error: Directory not found or is not a directory: {dir_path}")
#         return docs
#
#     found_files = 0
#     loaded_files = 0
#
#     # 遍历目录及其子目录中的所有文件
#     for f in p.rglob("*"):
#         if f.is_file():
#             found_files += 1
#             # 🌟 新增：打印找到的文件
#             print(f"Found file: {f.name} with suffix {f.suffix.lower()}")
#
#             if f.suffix.lower() == ".pdf":
#                 # ... (调用 load_pdf)
#                 file_docs = load_pdf(f)
#                 docs.extend(file_docs)
#                 if file_docs: loaded_files += 1
#             elif f.suffix.lower() in [".docx", ".doc"]:
#                 # ... (调用 load_docx)
#                 file_docs = load_docx(f)
#                 docs.extend(file_docs)
#                 if file_docs: loaded_files += 1
#             elif f.suffix.lower() in [".md", ".txt"]:
#                 # ... (直接加载)
#                 try:
#                     text = f.read_text(encoding="utf-8")
#                     if text.strip():
#                         docs.append(Document(page_content=text, metadata={"source": str(f)}))
#                         loaded_files += 1
#                     else:
#                         print(f"Skipped file (empty content): {f.name}")
#                 except Exception as e:
#                     print(f"Error reading text file {f.name}: {e}")
#             else:
#                 # 🌟 新增：打印跳过的文件类型
#                 print(f"Skipped file (unsupported type): {f.name}")
#
#     # 🌟 新增：总结结果
#     print(f"\nSummary: Found {found_files} files in total. Successfully loaded {loaded_files} files.")
#     return docs

