# RAG 检索全流程深度解析

> 本文以 `ebook-reader-rag.mjs` 为主线，系统梳理「输入一段文字 → 得到 AI 回答」背后的完整链路，重点回答 4 个核心问题：
> 1. 文字是怎么变成向量的？
> 2. Embedding 模型是怎么理解文字的？
> 3. Milvus 到底做了什么？
> 4. 最后和 LLM 是怎么交互的？

---

## 一、完整流程鸟瞰

在回答每个细节之前，先建立全局视角。整个 RAG 系统分两个阶段：

```
【阶段一：知识库构建（离线，只做一次）】  ← ebook-writer.mjs 负责

EPUB 文件
  │
  ├─ EPubLoader          → 按章节解析成文本
  ├─ RecursiveCharacterTextSplitter → 拆分为 500 字的小块（chunk）
  ├─ OpenAIEmbeddings    → 每个 chunk 变成 1024 维向量
  └─ MilvusClient.insert → 文本 + 向量 一起存入 Milvus


【阶段二：在线问答（每次用户提问）】  ← ebook-reader-rag.mjs 负责

用户输入问题
  │
  ├─ Step 1: OpenAIEmbeddings  → 问题也变成 1024 维向量
  ├─ Step 2: MilvusClient.search → 向量相似度检索，取 Top-K 片段
  ├─ Step 3: 构建上下文          → 把检索到的原文拼成字符串
  ├─ Step 4: 拼装 Prompt         → 角色设定 + 原文片段 + 用户问题
  └─ Step 5: ChatOpenAI.invoke   → LLM 生成最终回答
```

下面逐一深入每个环节。

---

## 二、文字是怎么变成向量的？

### 2.1 核心代码

```js
// ebook-reader-rag.mjs
const embeddings = new OpenAIEmbeddings({
  model: process.env.EMBEDDINGS_MODEL_NAME,  // 如 text-embedding-v3
  dimensions: 1024
});

async function getEmbedding(text) {
  const result = await embeddings.embedQuery(text);
  return result;  // 返回一个长度为 1024 的浮点数组
}
```

### 2.2 向量是什么

向量就是一个**固定长度的浮点数数组**。例如对于 1024 维的模型，一段文字会被转换成：

```
"鸠摩智会什么武功？"
  ↓ Embedding 模型
[ 0.0231, -0.1847, 0.3102, 0.0094, -0.2561, ... ]  ← 共 1024 个数字
```

这 1024 个数字共同描述了这段文字的"语义坐标"。

### 2.3 维度的含义

1024 维并不是有 1024 个独立的「含义槽」。这些维度是模型通过海量训练**自动学习**出来的特征空间，每个维度都是多种语义特征的混合压缩。

一个直观的比喻：
```
人类用「经纬度 + 海拔」3 个数字定位地球上任意一点
Embedding 模型用「1024 个数字」定位语义空间中任意一段文字
```

两段意思相近的文字，它们的向量在 1024 维空间中位置会很接近。

### 2.4 为什么是固定维度

不管输入的文字有多长（"好" 还是 "鸠摩智精通少林七十二绝技以及火焰刀神功"），输出的向量维度永远是 1024。

这是有意为之的设计：**向量的维度代表语义空间的"分辨率"，与文本长度无关**。这样才能用统一的方式比较任意两段文字的相似度。

---

## 三、Embedding 模型是怎么理解文字的？

### 3.1 从 Token 开始

模型不直接处理汉字，而是先把文字切成 **Token**（词片段）：

```
"鸠摩智会什么武功？"
  ↓ Tokenizer（分词）
["鸠", "摩", "智", "会", "什么", "武功", "？"]
```

每个 Token 先变成一个随机初始化的向量（词嵌入），这是模型参数的一部分。

### 3.2 注意力机制：理解上下文

Embedding 模型的核心是 **Transformer 的注意力机制（Attention）**。它让模型在处理每个词时，都能"看到"整个句子，从而理解词语间的关系。

以"段誉学的凌波微步"为例：

```
处理"凌波微步"时：
  → 注意力分配给"段誉"（施展者）：权重高
  → 注意力分配给"学的"（关系）：权重中
  → 注意力分配给"段"（前一字）：权重中
  
结果："凌波微步" 在这里的向量会包含「段誉」「武功名称」的语义信息
```

同一个词在不同语境中会得到不同的向量表示，这就是为什么模型能理解多义词和上下文依赖。

### 3.3 CLS Token：聚合全文语义

对于文本相似度任务，模型会在输入开头加一个特殊的 `[CLS]` Token。经过多层注意力计算后，这个 `[CLS]` Token 的向量会**汇聚整段文字的语义信息**，作为最终的文本向量输出。

```
输入: [CLS] 鸠 摩 智 会 什么 武功 ？
经过 N 层 Transformer ↓
输出: [CLS 向量] ← 这个向量代表整句话的语义，维度 = 1024
```

### 3.4 训练：语义是怎么"学"出来的

Embedding 模型通过对比学习训练：
- **语义相似的文本**（如问题和对应答案）→ 训练让它们的向量尽量接近
- **语义不相关的文本** → 训练让它们的向量尽量远离

经过在海量中文语料上的训练，模型形成了一个"语义地图"：

```
武功相关词在空间里聚集：
  乔峰 ─── 降龙十八掌
  段誉 ─── 凌波微步、六脉神剑
  虚竹 ─── 北冥神功

人物名字彼此有距离，但比起「食物」「建筑」等无关词语，天龙人物都在同一区域
```

### 3.5 embedQuery vs embedDocuments

LangChain 的 `OpenAIEmbeddings` 提供两个方法：

| 方法 | 使用场景 | 说明 |
|------|---------|------|
| `embedQuery(text)` | 对查询问题向量化 | 单条文本 |
| `embedDocuments(texts)` | 对知识库文档向量化 | 批量文本，效率更高 |

两者产出的向量维度相同，都可以做相似度比较。在本项目的 `ebook-writer.mjs` 中，为每个 chunk 调用的 `embedQuery` 其实也可以改成 `embedDocuments` 批量处理。

---

## 四、Milvus 到底做了什么？

### 4.1 Milvus 解决的核心问题

当知识库有几十万个 chunk（天龙八部全书被拆成了大量 500 字片段）时，如果对每个 chunk 都做余弦相似度计算，搜索一次就是几十万次计算，太慢。

**Milvus 做的事本质上就一件：快速在大量向量中找到最相似的 Top-K 个。**

```
朴素做法（MemoryVectorStore）：
  查询向量 vs 向量1 → 计算余弦相似度
  查询向量 vs 向量2 → 计算余弦相似度
  ...
  查询向量 vs 向量N → 计算余弦相似度（N 可能是几十万）
  排序取 Top-K
  复杂度：O(N) 次计算，数据多时极慢

Milvus 做法：
  建索引时：对所有向量预处理，建立 IVF（倒排文件索引）
  搜索时：先定位到最可能的"簇"，只在少数候选中精确计算
  复杂度：O(√N) 左右，万级数据毫秒级返回
```

### 4.2 本项目的 Schema 设计

`ebook-writer.mjs` 创建了如下结构：

```js
fields: [
  { name: 'id',          data_type: DataType.VarChar,     is_primary_key: true },
  { name: 'book_id',     data_type: DataType.VarChar },
  { name: 'book_name',   data_type: DataType.VarChar },
  { name: 'chapter_num', data_type: DataType.Int32 },
  { name: 'index',       data_type: DataType.Int32 },
  { name: 'content',     data_type: DataType.VarChar, max_length: 10000 },
  { name: 'vector',      data_type: DataType.FloatVector, dim: 1024 }  // ← 核心
]
```

每一条记录 = 一个 500 字的文本块 + 它对应的 1024 维向量 + 来源元数据（书名、章节、序号）。

`id` 的生成规则：`${bookId}_${chapterNum}_${chunkIndex}`，例如 `1_3_12` 表示书籍1第3章第12个片段。

### 4.3 IVF_FLAT 索引的工作原理

```js
await client.createIndex({
  index_type: IndexType.IVF_FLAT,
  metric_type: MetricType.COSINE,
  params: { nlist: 1024 }  // 把向量空间分成 1024 个簇
});
```

**建索引阶段（离线）**：
```
所有向量 → K-Means 聚类 → 划分成 1024 个"簇"
每个簇有一个"中心向量"（centroid）
建立倒排索引：簇中心 → 属于这个簇的所有向量
```

**搜索阶段（在线）**：
```
查询向量
  ↓
计算与 1024 个簇中心的距离（只需 1024 次计算）
  ↓
选出最近的几个簇（nprobe 参数控制，默认搜索少数几个簇）
  ↓
只在这几个簇内部精确计算余弦相似度
  ↓
返回 Top-K 结果
```

这就是为什么建索引用 `params: { nlist: 1024 }`——这个数字越大，簇越细，精度越高但建索引越慢。

### 4.4 COSINE 相似度的含义

余弦相似度衡量的是两个向量的**方向**是否接近，而不是长度：

```
score = cos(θ) = (A · B) / (|A| × |B|)

score = 1.0   → 方向完全一致，语义完全相同
score = 0.9+  → 非常相似
score = 0.7~  → 有一定相关性
score = 0.0   → 语义完全不相关
score = -1.0  → 语义相反（极少出现在文本中）
```

在 `ebook-reader-rag.mjs` 的输出中可以看到每个检索结果的 score：
```
[片段 1] 相似度: 0.8912  ← 这个片段和问题最相关
[片段 2] 相似度: 0.8341
[片段 3] 相似度: 0.7893
```

### 4.5 loadCollection 的必要性

```js
// ebook-reader-rag.mjs
await client.loadCollection({ collection_name: COLLECTION_NAME });
```

Milvus 的数据平时存在**磁盘**上。`loadCollection` 把数据加载到**内存**，才能执行搜索。这是 Milvus 的设计选择：把热数据放内存以保证搜索速度，同时通过持久化保证数据安全。

```
磁盘（持久化，重启不丢失）
    └─ loadCollection() ─→ 内存（可搜索，毫秒级响应）
```

### 4.6 检索调用

```js
const searchResult = await client.search({
  collection_name: COLLECTION_NAME,
  vector: queryVector,           // 问题的 1024 维向量
  limit: k,                      // 取最相似的 k 个片段（本例 k=5）
  metric_type: MetricType.COSINE,
  output_fields: ['id', 'book_id', 'chapter_num', 'index', 'content']
});
```

Milvus 返回的每条结果包含：
- `score`：余弦相似度（0~1）
- `content`：原始文本片段（最重要，这是给 LLM 的"证据"）
- `chapter_num`、`index` 等：来源元数据，用于引用和调试

---

## 五、最后和 LLM 交互

### 5.1 为什么需要 RAG，不直接问 LLM？

```
直接问 LLM "鸠摩智会什么武功？"：
  → LLM 可能回答，但内容来自训练数据，可能过时或不准确
  → LLM 无法引用原文，无法追溯信息来源
  → 对于私有文档（公司内部资料），LLM 根本不知道

RAG 的做法：
  → 先从知识库里找到最相关的原文片段
  → 把原文"塞进" Prompt，让 LLM 基于原文回答
  → LLM 变成"阅读理解机器"，而不是"记忆回放机器"
```

### 5.2 Prompt 的构造

这是 RAG 的核心设计，代码在 `ebook-reader-rag.mjs` 第 102-116 行：

```js
const context = retrievedContent
  .map((item, i) => `[片段 ${i + 1}]\n章节: 第 ${item.chapter_num} 章\n内容: ${item.content}`)
  .join('\n\n━━━━━\n\n');

const prompt = `你是一个专业的《天龙八部》小说助手。基于小说内容回答问题，用准确、详细的语言。

请根据以下《天龙八部》小说片段内容回答问题：
${context}

用户问题: ${question}

回答要求：
1. 如果片段中有相关信息，请结合小说内容给出详细、准确的回答
2. 可以综合多个片段的内容，提供完整的答案
3. 如果片段中没有相关信息，请如实告知用户
4. 回答要准确，符合小说的情节和人物设定
5. 可以引用原文内容来支持你的回答

AI 助手的回答:`;
```

Prompt 的三层结构：
```
① 角色设定（System 角色）
   "你是一个专业的《天龙八部》小说助手..."
   → 告诉 LLM 它的身份和行为准则

② 检索到的上下文（知识注入）
   [片段1] 章节: 第 X 章 内容: ...
   [片段2] 章节: 第 Y 章 内容: ...
   → 这是 RAG 的核心：把"证据"直接喂给 LLM

③ 用户问题 + 回答约束
   "用户问题: 鸠摩智会什么武功？"
   → 明确告知 LLM 要回答什么，以及如何回答
```

### 5.3 LLM 调用

```js
const model = new ChatOpenAI({
  temperature: 0.7,
  model: process.env.MODEL_NAME,
});

const response = await model.invoke(prompt);
console.log(response.content);
```

`temperature: 0.7` 控制回答的"创意程度"：
- `0` → 完全确定性，每次回答一样，适合精确问答
- `0.7` → 有一定随机性，回答更自然流畅
- `1.0+` → 创意性强，可能"发挥过度"，不适合知识问答

### 5.4 LLM 的本质角色

在 RAG 系统里，LLM 扮演的不是"记忆者"，而是"理解者 + 表达者"：

```
Milvus 负责：找到最相关的原文片段（向量相似度检索）
LLM 负责：理解这些片段 + 组织语言 + 生成流畅的回答

LLM 的能力贡献：
  ✓ 综合多个片段的信息，形成连贯答案
  ✓ 理解问题的隐含意图
  ✓ 识别片段中的关键信息
  ✓ 用自然流畅的语言表达
  ✓ 当片段信息不足时，如实告知用户
```

---

## 六、完整端到端数据流

以提问「鸠摩智会什么武功？」为例，完整追踪数据流：

```
用户输入: "鸠摩智会什么武功？"
  │
  ▼
【Step 1: 文本 → 向量】
  embeddings.embedQuery("鸠摩智会什么武功？")
    → 调用 OpenAI Embedding API（text-embedding-v3）
    → 返回: [0.0231, -0.1847, 0.3102, ...]  ← 1024 个数字
  │
  ▼
【Step 2: 向量 → Top-5 片段】
  client.search({ vector: [0.0231, ...], limit: 5, metric_type: COSINE })
    → Milvus IVF_FLAT 索引定位相关簇
    → 计算余弦相似度，排序
    → 返回 5 条结果，每条含 score + content + chapter_num 等
  │
  ├─ [片段1] score: 0.89  第4章：鸠摩智笑道，老僧精通火焰刀...
  ├─ [片段2] score: 0.84  第6章：鸠摩智使出少林七十二绝技...
  ├─ [片段3] score: 0.81  第9章：鸠摩智天资聪颖，以小无相功...
  ├─ [片段4] score: 0.78  ...
  └─ [片段5] score: 0.75  ...
  │
  ▼
【Step 3: 构建 Prompt】
  "你是专业的天龙八部助手...
   [片段1] 第4章: 鸠摩智笑道，老僧精通火焰刀...
   [片段2] 第6章: 鸠摩智使出少林七十二绝技...
   ...
   用户问题: 鸠摩智会什么武功？"
  │
  ▼
【Step 4: LLM 生成回答】
  model.invoke(prompt)
    → 调用 ChatOpenAI（如 DeepSeek / GPT 等）
    → LLM 阅读 5 个片段，综合信息
    → 返回: "鸠摩智是天竺密宗高僧，武功极为高强。
             他精通火焰刀法，并以小无相功催动少林
             七十二绝技，包括..."
  │
  ▼
用户看到回答
```

---

## 七、关键知识点速查

| 知识点 | 本质 | 在代码中的体现 |
|--------|------|--------------|
| **Tokenization** | 把文字切成模型能处理的最小单位 | OpenAI API 内部自动完成 |
| **Embedding** | 把 Token 序列映射为一个固定维度向量 | `embeddings.embedQuery(text)` |
| **语义空间** | 意思相近的文本向量距离近 | COSINE score 高 = 语义接近 |
| **Chunk** | 文本分割的最小检索单元 | `chunkSize: 500, chunkOverlap: 50` |
| **chunkOverlap** | 相邻 chunk 重叠 50 字，避免语义断裂 | `RecursiveCharacterTextSplitter` 参数 |
| **IVF_FLAT** | 向量索引算法，分簇加速检索 | `createIndex` 时指定 |
| **COSINE** | 余弦相似度，方向一致 = 语义相近 | `metric_type: MetricType.COSINE` |
| **Top-K** | 取相似度最高的 K 个片段 | `limit: k`（本例 k=5） |
| **Prompt 注入** | 把检索到的原文塞进 LLM 的输入 | 字符串拼接 context + question |
| **temperature** | 控制 LLM 输出的随机程度 | `temperature: 0.7` |
| **RAG 本质** | 检索增强：让 LLM 基于真实文档回答 | 两步：先检索，再生成 |

---

## 八、为什么 RAG 比"直接把全书喂给 LLM"好？

```
方案A：把整本《天龙八部》（约 200 万字）直接放进 Prompt
  问题：
  ✗ Context Window 有限（通常 128k~200k Token）
  ✗ 超长文本影响 LLM 注意力，回答质量下降
  ✗ 每次问题都要传输大量 Token，API 费用极高
  ✗ 延迟高（LLM 处理超长输入很慢）

方案B：RAG（本项目的做法）
  ✓ 只传输最相关的 5 个片段（约 2500 字），Token 消耗极少
  ✓ LLM 聚焦在少量高质量上下文上，回答更准确
  ✓ 知识库与 LLM 解耦，知识库可以无限扩展
  ✓ 速度快，成本低
```

这就是 RAG（Retrieval-Augmented Generation，检索增强生成）名字的由来：先**检索**（Retrieval），再**增强生成**（Augmented Generation）。
