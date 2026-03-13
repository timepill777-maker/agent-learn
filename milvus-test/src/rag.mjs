import "dotenv/config";
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node';
import { ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";

const COLLECTION_NAME = 'ai_diary';
const VECTOR_DIM = 1024;

// 语言模型：负责最终理解上下文、生成自然语言回答
// temperature=0.7 让回答更有温度感（比 0 更灵活，不像纯事实问答那么死板）
const model = new ChatOpenAI({
  temperature: 0.7,
  model: process.env.MODEL_NAME,
  apiKey: process.env.OPENAI_API_KEY,
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL,
  },
});

// 嵌入模型：把文本转成向量，用于语义检索（不生成回答）
const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.OPENAI_API_KEY,
  model: process.env.EMBEDDINGS_MODEL_NAME,
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL
  },
  dimensions: VECTOR_DIM
});

// Milvus 客户端：替代 MemoryVectorStore，提供持久化的向量存储和检索
// 优势：数据不会因程序重启而消失，知识库可以增量积累
const client = new MilvusClient({
  address: 'localhost:19530'
});

/**
 * 把文本转成向量嵌入
 */
async function getEmbedding(text) {
  const result = await embeddings.embedQuery(text);
  return result;
}

/**
 * RAG Step 1+2：从 Milvus 检索与问题最相关的日记
 * @param {string} question - 用户的问题
 * @param {number} k - 返回最相似的 k 条日记
 */
async function retrieveRelevantDiaries(question, k = 2) {
  try {
    // Step 1：把问题文本转成向量
    const queryVector = await getEmbedding(question);

    // Step 2：在 Milvus 中执行向量相似度搜索
    // 返回 score 最高（余弦相似度最大）的 k 条日记
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME,
      vector: queryVector,
      limit: k,
      metric_type: MetricType.COSINE,
      output_fields: ['id', 'content', 'date', 'mood', 'tags']
    });

    return searchResult.results;
  } catch (error) {
    console.error('检索日记时出错:', error.message);
    return [];
  }
}

/**
 * 完整的 RAG 流程：检索相关日记 → 构建上下文 → 拼装 prompt → LLM 生成回答
 * @param {string} question - 用户的问题
 * @param {number} k - 检索的日记条数
 */
async function answerDiaryQuestion(question, k = 2) {
  try {
    console.log('='.repeat(80));
    console.log(`问题: ${question}`);
    console.log('='.repeat(80));

    // ─── RAG Step 1+2: 检索相关日记 ──────────────────────────────────────────
    console.log('\n【检索相关日记】');
    const retrievedDiaries = await retrieveRelevantDiaries(question, k);

    if (retrievedDiaries.length === 0) {
      console.log('未找到相关日记');
      return '抱歉，我没有找到相关的日记内容。';
    }

    // 打印检索到的日记和相似度分数，便于观察检索效果
    // Milvus COSINE 搜索的 score 直接就是余弦相似度（0~1），无需像 MemoryVectorStore 那样用 1-score 换算
    retrievedDiaries.forEach((diary, i) => {
      console.log(`\n[日记 ${i + 1}] 相似度: ${diary.score.toFixed(4)}`);
      console.log(`日期: ${diary.date}`);
      console.log(`心情: ${diary.mood}`);
      console.log(`标签: ${diary.tags?.join(', ')}`);
      console.log(`内容: ${diary.content}`);
    });

    // ─── RAG Step 3: 构建上下文 ───────────────────────────────────────────────
    // 把检索到的多条日记格式化成结构化文本，作为 LLM 的参考资料
    const context = retrievedDiaries
      .map((diary, i) => {
        return `[日记 ${i + 1}]
日期: ${diary.date}
心情: ${diary.mood}
标签: ${diary.tags?.join(', ')}
内容: ${diary.content}`;
      })
      .join('\n\n━━━━━\n\n');

    // ─── RAG Step 4: 构建 prompt ──────────────────────────────────────────────
    // 关键设计：
    // 1. 明确角色（"温暖贴心的 AI 日记助手"）→ 控制回答风格
    // 2. 提供日记上下文 → 让 LLM 基于真实内容回答，抑制幻觉
    // 3. 详细的回答要求 → 引导 LLM 给出高质量、有同理心的回答
    const prompt = `你是一个温暖贴心的 AI 日记助手。基于用户的日记内容回答问题，用亲切自然的语言。

请根据以下日记内容回答问题：
${context}

用户问题: ${question}

回答要求：
1. 如果日记中有相关信息，请结合日记内容给出详细、温暖的回答
2. 可以总结多篇日记的内容，找出共同点或趋势
3. 如果日记中没有相关信息，请温和地告知用户
4. 用第一人称"你"来称呼日记的作者
5. 回答要有同理心，让用户感到被理解和关心

AI 助手的回答:`;

    // ─── RAG Step 5: LLM 生成最终回答 ────────────────────────────────────────
    console.log('\n【AI 回答】');
    const response = await model.invoke(prompt);
    console.log(response.content);
    console.log('\n');

    return response.content;
  } catch (error) {
    console.error('回答问题时出错:', error.message);
    return '抱歉，处理您的问题时出现了错误。';
  }
}

async function main() {
  try {
    console.log('连接到 Milvus...');
    await client.connectPromise;
    console.log('✓ 已连接\n');

    // 前提：需要先运行 insert.mjs 把日记数据写入 Milvus
    await answerDiaryQuestion("我最近做了什么让我感到快乐的事情？", 2);
  } catch (error) {
    console.error('错误:', error.message);
  }
}

main();
