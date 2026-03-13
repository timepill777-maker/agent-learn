import "dotenv/config";
import { MilvusClient } from '@zilliz/milvus2-sdk-node';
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

    // ─── Milvus 的更新机制：upsert ────────────────────────────────────────────
    // Milvus 没有传统意义的 UPDATE 操作。
    // 更新通过 upsert（"insert or update"）实现：
    //   - 如果主键已存在 → 删除旧记录，插入新记录
    //   - 如果主键不存在 → 直接插入新记录

    console.log('Updating diary entry...');
    const updateId = 'diary_001';
    const updatedContent = {
      id: updateId,
      // 把原来 happy 的日记内容换成 sad 的内容
      content: '今天下了一整天的雨，心情很糟糕。工作上遇到了很多困难，感觉压力很大。一个人在家，感觉特别孤独。',
      date: '2026-01-10',
      mood: 'sad',
      tags: ['生活', '散步', '朋友']
    };

    // 为什么必须重新生成向量？
    // 向量是文本语义的数字表达，文本内容变了语义也变了。
    // 如果只改文本字段而复用旧向量，搜索时还会按旧内容的语义匹配，结果错误。
    console.log('Generating new embedding...');
    const vector = await getEmbedding(updatedContent.content);

    // 把新的文本字段和新生成的向量合并成一条完整记录
    const updateData = { ...updatedContent, vector };

    // upsert 接口和 insert 用法相同，区别在于：主键冲突时会覆盖旧数据
    const result = await client.upsert({
      collection_name: COLLECTION_NAME,
      data: [updateData]
    });

    console.log(`✓ Updated diary entry: ${updateId}`);
    console.log(`  New content: ${updatedContent.content}`);
    console.log(`  New mood: ${updatedContent.mood}`);
    console.log(`  New tags: ${updatedContent.tags.join(', ')}\n`);

  } catch (error) {
    console.error('Error:', error.message);
  }
}

main();
