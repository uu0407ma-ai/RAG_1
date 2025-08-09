from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from openai import OpenAI
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 数据
documents = [
    "界面新闻是中国具有影响力的原创财经新媒体，由上海报业集团出品，2014年9月创立。界面新闻客户端曾被中央网信办评为 App影响力十佳。2017—2022年位居艾瑞商业资讯类移动App指数第一名",
    "企业价值观：真实准确、客观公正、有担当 ，Slogan：界面新闻，只服务于独立思考的人群",
    "创始人： 何力，毕业于首都师范大学，2014年参与创立界面新闻并担任CEO，界面新闻是中国具有影响力的原创财经新媒体，由上海报业集团出品"
]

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



def get_embeddings(texts):
    embeddings = model.encode(texts, normalize_embeddings=True)
    return np.array(embeddings)
    
# 索引文件路径
index_file_path = "m3e_faiss_index.bin"

# 判断是否已存在索引文件
if os.path.exists(index_file_path):
    print(f"从本地加载索引: {index_file_path}")
    index = faiss.read_index(index_file_path)
else:
    print("本地索引不存在，创建新索引")
    # 生成文档嵌入
    doc_embeddings = get_embeddings(documents)

    # 初始化 FAISS 索引
    dimension = doc_embeddings.shape[1]  # 768 for m3e-base
    index = faiss.IndexFlatL2(dimension)
    index.add(doc_embeddings)

    # 保存索引
    faiss.write_index(index, index_file_path)
    print(f"索引创建并保存成功: {index_file_path}\n")
    

# 检索函数
def retrieve_docs(query, index, k=3):
    query_embedding = get_embeddings([query])
    distances, indices = index.search(query_embedding, k)
    return [documents[i] for i in indices[0]]

# GPT-4 生成回答

client = OpenAI(
    api_key="sk-1ae2d08d08c64820bfa7e13c07ac066d",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)


def generate_answer(query, retrieved_docs):
    context = "\n".join(retrieved_docs)
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

    response = client.chat.completions.create(
        model="qwen-turbo",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        # max_tokens=150
    )
    return response.choices[0].message.content

def main():
    # 测试
    query = "界面新闻的创始人是谁？"
    print("Query:", query)
    retrieved_docs = retrieve_docs(query, index)
    # 打印检索到的文档
    print("检索到的文档：")
    for doc in retrieved_docs:
        print(doc)
    answer = generate_answer(query, retrieved_docs)
    print("Answer:", answer)

if __name__ == "__main__":
    main()
    