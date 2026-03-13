import "dotenv/config";
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node';
import { OpenAIEmbeddings } from "@langchain/openai";

const COLLECTION_NAME = 'ai_diary';
const VECTOR_DIM = 1024;

const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.OPENAI_API_KEY,
  model: process.env.EMBEDDINGS_MODEL_NAME,
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL
  },
  dimensions: VECTOR_DIM
});

const client = new MilvusClient({
  address: 'localhost:19530'
});

async function getEmbedding(text) {
  const result = await embeddings.embedQuery(text);
  return result;
}

async function main() {
  try {
    console.log('Connecting to Milvus...');
    await client.connectPromise;
    console.log('✓ Connected\n');

    // ─── 向量搜索流程 ─────────────────────────────────────────────────────────
    // 本质：把问题文本转成向量，在 Milvus 中找"语义最接近"的 Top-K 条记录

    console.log('Searching for similar diary entries...');
    // const query = '我做饭或学习的日记';
    // const query = '我看户外活动的日记';
     const query = '我最近学习了什么'
    console.log(`Query: "${query}"\n`);

    // Step 1：把查询文本转成向量
    // 必须用和插入时相同的嵌入模型，否则向量空间不一致，结果无意义
    const queryVector = await getEmbedding(query);

    // Step 2：在 Milvus 中执行向量搜索
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME,
      vector: queryVector,              // 查询向量（1024 维浮点数组）
      limit: 2,                         // Top-K：返回最相似的 2 条，k 越大结果越多但可能引入噪音
      metric_type: MetricType.COSINE,   // 必须和建索引时的 metric_type 保持一致
      output_fields: ['id', 'content', 'date', 'mood', 'tags']  // 指定要返回的字段，不写则只有 id 和 score
    });

    // Step 3：处理搜索结果
    // searchResult.results 是按相似度从高到低排序的数组
    console.log(`Found ${searchResult.results.length} results:\n`);
    searchResult.results.forEach((item, index) => {
      // item.score：使用 COSINE 度量时，score 就是余弦相似度（0~1，越接近 1 越相似）
      // 注意：这和 MemoryVectorStore 不同，MemoryVectorStore 返回的是"距离"，需要用 1-score 换算
      console.log(`${index + 1}. [Score: ${item.score.toFixed(4)}]`);
      console.log(`   ID: ${item.id}`);
      console.log(`   Date: ${item.date}`);
      console.log(`   Mood: ${item.mood}`);
      console.log(`   Tags: ${item.tags?.join(', ')}`);
      console.log(`   Content: ${item.content}\n`);
    });

  } catch (error) {
    console.error('Error:', error.message);
  }
}

main();
