import "dotenv/config";
import { MilvusClient, DataType, MetricType, IndexType } from '@zilliz/milvus2-sdk-node';
import { OpenAIEmbeddings } from "@langchain/openai";

// Collection 名称，相当于关系型数据库中的"表名"
const COLLECTION_NAME = 'ai_diary';

// 向量维度：必须和嵌入模型的输出维度一致
// text-embedding-v3 默认输出 1536 维，这里通过 dimensions 参数压缩到 1024 维以节省存储
const VECTOR_DIM = 1024;

// 嵌入模型：把文本转成向量，用于后续的语义搜索
const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.OPENAI_API_KEY,
  model: process.env.EMBEDDINGS_MODEL_NAME,
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL
  },
  dimensions: VECTOR_DIM
});

// Milvus 客户端，默认端口 19530（gRPC 接口）
const client = new MilvusClient({
  address: 'localhost:19530'
});

// 工具函数：把单条文本转成向量
async function getEmbedding(text) {
  const result = await embeddings.embedQuery(text);
  return result;
}

async function main() {
  try {
    console.log('Connecting to Milvus...');
    await client.connectPromise;
    console.log('✓ Connected\n');

    // ─── Step 1: 创建集合（Schema 定义）─────────────────────────────────────
    // 相当于 SQL 的 CREATE TABLE，定义每个字段的名称和类型
    console.log('Creating collection...');
    await client.createCollection({
      collection_name: COLLECTION_NAME,
      fields: [
        // 主键字段：VarChar 类型，is_primary_key=true，相当于 SQL 的 PRIMARY KEY
        { name: 'id', data_type: DataType.VarChar, max_length: 50, is_primary_key: true },

        // 向量字段：FloatVector 类型，dim 必须和嵌入模型输出维度一致（这里是 1024）
        // 每个 Collection 必须有且只有一个向量字段
        { name: 'vector', data_type: DataType.FloatVector, dim: VECTOR_DIM },

        // 普通文本字段：VarChar 需要指定最大长度 max_length
        { name: 'content', data_type: DataType.VarChar, max_length: 5000 },
        { name: 'date', data_type: DataType.VarChar, max_length: 50 },
        { name: 'mood', data_type: DataType.VarChar, max_length: 50 },

        // 数组字段：Array 类型，需指定元素类型 element_type 和最大容量 max_capacity
        { name: 'tags', data_type: DataType.Array, element_type: DataType.VarChar, max_capacity: 10, max_length: 50 }
      ]
    });
    console.log('Collection created');

    // ─── Step 2: 创建向量索引 ────────────────────────────────────────────────
    // 索引是加速向量搜索的关键：没有索引，搜索时需要遍历所有向量（O(n)），有了索引可以大幅加速
    // 建议：先建索引再 load，否则索引不会立即对已加载的集合生效
    console.log('\nCreating index...');
    await client.createIndex({
      collection_name: COLLECTION_NAME,
      field_name: 'vector',             // 对向量字段建索引
      index_type: IndexType.IVF_FLAT,   // IVF_FLAT：倒排文件索引，精度高，中等数据量推荐
      metric_type: MetricType.COSINE,   // COSINE：余弦相似度，文本语义搜索首选
      params: { nlist: 1024 }           // nlist：聚类中心数，越大精度越高但内存越多
    });
    console.log('Index created');

    // ─── Step 3: 加载集合到内存 ──────────────────────────────────────────────
    // Milvus 数据平时存在磁盘，搜索前必须 load 到内存，否则 search 会报错
    // 集合数据量大时，load 可能需要几秒钟
    console.log('\nLoading collection...');
    await client.loadCollection({ collection_name: COLLECTION_NAME });
    console.log('Collection loaded');

    // ─── Step 4: 准备数据 ────────────────────────────────────────────────────
    console.log('\nInserting diary entries...');
    const diaryContents = [
      {
        id: 'diary_001',
        content: '今天天气很好，去公园散步了，心情愉快。看到了很多花开了，春天真美好。',
        date: '2026-01-10',
        mood: 'happy',
        tags: ['生活', '散步']
      },
      {
        id: 'diary_002',
        content: '今天工作很忙，完成了一个重要的项目里程碑。团队合作很愉快，感觉很有成就感。',
        date: '2026-01-11',
        mood: 'excited',
        tags: ['工作', '成就']
      },
      {
        id: 'diary_003',
        content: '周末和朋友去爬山，天气很好，心情也很放松。享受大自然的感觉真好。',
        date: '2026-01-12',
        mood: 'relaxed',
        tags: ['户外', '朋友']
      },
      {
        id: 'diary_004',
        content: '今天学习了 Milvus 向量数据库，感觉很有意思。向量搜索技术真的很强大。',
        date: '2026-01-12',
        mood: 'curious',
        tags: ['学习', '技术']
      },
      {
        id: 'diary_005',
        content: '晚上做了一顿丰盛的晚餐，尝试了新菜谱。家人都说很好吃，很有成就感。',
        date: '2026-01-13',
        mood: 'proud',
        tags: ['美食', '家庭']
      }
    ];

    // ─── Step 5: 批量向量化并插入 ────────────────────────────────────────────
    // Promise.all 并行生成所有日记的向量，比串行快得多
    // 每条数据需要同时包含文本字段和向量字段
    console.log('Generating embeddings...');
    const diaryData = await Promise.all(
      diaryContents.map(async (diary) => ({
        ...diary,
        vector: await getEmbedding(diary.content)  // 对 content 字段生成向量
      }))
    );

    const insertResult = await client.insert({
      collection_name: COLLECTION_NAME,
      data: diaryData
    });
    // insert_cnt 是实际插入成功的条数
    console.log(`✓ Inserted ${insertResult.insert_cnt} records\n`);

  } catch (error) {
    console.error('Error:', error.message);
  }
}

main();
