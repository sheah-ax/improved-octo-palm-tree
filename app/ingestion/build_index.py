#5. app/ingestion/build_index.py
# 利用上一个环节的代码将文档切碎后写入chroma
from app.ingestion.loader import load_docs, split_docs
from app.deps import get_embeddings, get_vs


# app/ingestion/build_index.py (修正后的代码)
def main():
    try:
        docs = split_docs(load_docs("./data/docs"))
        print(f"Loaded and split {len(docs)} documents.")

        # 打印前几个文档的内容，检查是否是有效字符串
        for doc in docs[:5]:
            print(f"Document content: {doc.page_content[:100]}")

        vs = get_vs()  # 获取 Chroma 实例
        print("✅ 正在将文档添加到 ChromaDB 服务...")
        # 这一步会通过网络将文档和向量发送到 ChromaDB 服务端，并自动持久化
        vs.add_documents(docs)
        print("🎉 文档添加完成，数据已在 ChromaDB 服务端持久化。")

        # 🚨 删除 vs.persist() 及其 try...except 块
        # 因为在使用 HttpClient 时，该方法不存在

    except Exception as e:
        print(f"Error in processing documents: {e}")
        print(f"Error type: {type(e)}")


# ... (如果 main() 中没有其他代码，则保持不变)



if __name__ == "__main__":
    main()  # 为啥这里放一个main，主要我们打算用来做脚本，单元测试好，但是脚本也要随时运行，所以我放了一个main在里面，随时python -m app.ingestion.build_index
