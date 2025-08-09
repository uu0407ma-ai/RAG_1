from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from openai import OpenAI
import os
import re
from file_utils import load_documents_from_directory

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# 加载文档
documents, sources, errors = load_documents_from_directory("./docs")

# 显示结果
print(f"\n成功加载 {len(documents)} 个文档:")
for i, (doc, source) in enumerate(zip(documents, sources)):
    print(f"\n文档 {i+1} 来源: {source}")
    # 只显示文档的开头部分
    preview = doc[:200] + "..." if len(doc) > 200 else doc
    print(f"内容预览: {preview}")

# 如果有错误，显示错误信息
if errors:
    print("\n加载过程中出现以下错误:")
    for error in errors:
        print(f"- {error}")

 

# 加载 M3E 模型（先检查本地是否存在）
local_model_path = 'local_m3e_model'
if os.path.exists(local_model_path):
    print(f"从本地加载模型: {local_model_path}")
    model = SentenceTransformer(local_model_path)
else:
    print(f"本地模型不存在，从网络加载: moka-ai/m3e-base")
    model = SentenceTransformer('moka-ai/m3e-base')
    # 保存到本地，以便下次使用
    print(f"保存模型到本地: {local_model_path}")
    model.save(local_model_path)

# 打印加载成功
print("模型加载成功！\n")

# 文档分块函数
def chunk_document(text, max_chars=500, overlap=100):
    """
    将长文档切分成较小的块，使用滑动窗口确保上下文连贯性
    
    参数:
        text: 要切分的文本
        max_chars: 每个块的最大字符数
        overlap: 相邻块之间的重叠字符数
    
    返回:
        chunks: 切分后的文本块列表
    """
    # 如果文本长度小于最大长度，直接返回
    if len(text) <= max_chars:
        return [text]
    
    chunks = []
    start = 0
    last_end = 0  # 跟踪上一次的结束位置
    
    while start < len(text):
        # 确定当前块的结束位置
        end = min(start + max_chars, len(text))
        
        # 如果没有到达文本末尾且不是最后一块，尝试在句子边界切分
        if end < len(text):
            # 在结束位置查找最近的句子结束标记
            sentence_ends = [
                m.end() for m in re.finditer(r'[。！？.!?]\s*', text[start:end])
            ]
            
            if sentence_ends:  # 如果找到句子结束标记，在最后一个句子结束处切分
                end = start + sentence_ends[-1]
            else:  # 如果没有找到，尝试在单词或标点处切分
                last_space = text[start:end].rfind(' ')
                last_punct = max(text[start:end].rfind('，'), text[start:end].rfind(','))
                cut_point = max(last_space, last_punct)
                
                if cut_point > 0:  # 如果找到了合适的切分点
                    end = start + cut_point + 1
        
        # 添加当前块到结果列表
        chunks.append(text[start:end])
        
        # 检测是否有进展
        if end <= last_end:
            # 如果没有进展，强制向前移动，避免死循环
            end = min(last_end + 1, len(text))
            # 重新添加块，覆盖之前添加的
            chunks[-1] = text[start:end]
            
            # 如果已到达文本末尾，退出循环
            if end >= len(text):
                break
        
        # 记录本次结束位置
        last_end = end
        
        # 移动开始位置，考虑重叠
        start = end - overlap
        
        # 确保开始位置不会后退
        if start < 0:
            start = 0
            
        # 确保有进展，避免死循环
        if start >= end:
            start = end
            
        # 如果到达文本末尾，退出循环
        if start >= len(text):
            break
    
    return chunks

def get_embeddings(texts):
    """
    获取文本嵌入向量
    
    参数:
        texts: 文本列表
    
    返回:
        numpy数组形式的嵌入向量
    """
    embeddings = model.encode(texts, normalize_embeddings=True)
    return np.array(embeddings)

# 文档和chunk的映射关系
document_to_chunks = {}
chunks_to_document = {}
all_chunks = []

# 索引文件路径
index_file_path = "m3e_faiss_index.bin"
chunks_map_path = "chunks_mapping.npy"

# 判断是否已存在索引文件
if os.path.exists(index_file_path) and os.path.exists(chunks_map_path):
    print(f"从本地加载索引和映射: {index_file_path}, {chunks_map_path}")
    index = faiss.read_index(index_file_path)
    # 加载映射关系
    mapping_data = np.load(chunks_map_path, allow_pickle=True).item()
    document_to_chunks = mapping_data['doc_to_chunks']
    chunks_to_document = mapping_data['chunks_to_doc']
    all_chunks = mapping_data['all_chunks']
else:
    print("本地索引不存在，创建新索引")
    # 处理文档并分块
    for doc_id, doc in enumerate(documents):
        # 对长文档进行分块
        chunks = chunk_document(doc)
        
        # 存储映射关系
        document_to_chunks[doc_id] = []
        for chunk in chunks:
            chunk_id = len(all_chunks)
            all_chunks.append(chunk)
            document_to_chunks[doc_id].append(chunk_id)
            chunks_to_document[chunk_id] = doc_id
    
    # 生成文档块嵌入
    chunk_embeddings = get_embeddings(all_chunks)

    # 初始化 FAISS 索引
    dimension = chunk_embeddings.shape[1]  # 768 for m3e-base
    index = faiss.IndexFlatL2(dimension)
    index.add(chunk_embeddings)

    # 保存索引
    faiss.write_index(index, index_file_path)
    
    # 保存映射关系
    mapping_data = {
        'doc_to_chunks': document_to_chunks,
        'chunks_to_doc': chunks_to_document,
        'all_chunks': all_chunks
    }
    np.save(chunks_map_path, mapping_data)
    
    print(f"索引创建并保存成功: {index_file_path}\n")

# 检索函数
def retrieve_docs(query, index, k=5):
    """
    检索最相关的文档
    
    参数:
        query: 查询文本
        index: FAISS索引
        k: 返回的相关chunk数量
    
    返回:
        按相关性排序的原始文档列表
    """
    query_embedding = get_embeddings([query])
    distances, chunk_indices = index.search(query_embedding, k)
    
    # 获取包含这些chunks的原始文档ID
    retrieved_doc_ids = set()
    retrieved_chunks = []
    
    for chunk_idx in chunk_indices[0]:
        if chunk_idx >= 0 and chunk_idx < len(all_chunks):  # 确保索引有效
            doc_id = chunks_to_document.get(int(chunk_idx))
            if doc_id is not None:
                retrieved_doc_ids.add(doc_id)
                retrieved_chunks.append((doc_id, all_chunks[int(chunk_idx)]))
    
    # 获取原始文档
    retrieved_docs = [documents[doc_id] for doc_id in retrieved_doc_ids]
    
    # 返回文档和对应的相关块
    return retrieved_docs, retrieved_chunks

# GPT-4 生成回答
client = OpenAI(
    api_key="sk-1ae2d08d08c64820bfa7e13c07ac066d",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

def generate_answer(query, retrieved_docs, retrieved_chunks):
    """
    基于检索到的文档生成回答
    
    参数:
        query: 用户查询
        retrieved_docs: 检索到的完整文档
        retrieved_chunks: 检索到的文档块
    
    返回:
        生成的回答
    """
    # 构建上下文，包含原始文档和相关块
    context = "原始文档:\n" + "\n".join(retrieved_docs)
    
    # 添加相关块信息
    context += "\n\n相关文本块:\n"
    for doc_id, chunk in retrieved_chunks:
        context += f"[文档{doc_id}] {chunk}\n"
    
    prompt = f"上下文信息:\n{context}\n\n问题: {query}\n请基于上下文信息回答问题:"
    
    response = client.chat.completions.create(
        model="qwen-turbo",
        messages=[
            {"role": "system", "content": "你是一个专业的问答助手。请仅基于提供的上下文信息回答问题，不要添加任何未在上下文中提及的信息。"},
            {"role": "user", "content": prompt}
        ],
        # max_tokens=150
    )
    return response.choices[0].message.content

def main():
    # 测试
    query = "界面新闻公司的简洁，100字左右"
    print("Query:", query)
    
    retrieved_docs, retrieved_chunks = retrieve_docs(query, index)
    
    # 打印检索到的文档
    print("检索到的文档：")
    for doc in retrieved_docs:
        print(doc)
    
    # 打印检索到的文本块
    print("\n检索到的相关文本块：")
    for doc_id, chunk in retrieved_chunks:
        print(f"[文档{doc_id}] {chunk}")
    
    answer = generate_answer(query, retrieved_docs, retrieved_chunks)
    print("\nAnswer:", answer)

if __name__ == "__main__":
    main()