# RAG 学习笔记：从零理解检索增强生成

> 本文档基于 `src/hello-rag.mjs` 初学案例，系统梳理 RAG 的核心概念与完整工作流程。

---

## 一、RAG 是什么，解决什么问题

### 大模型的"知识盲区"问题

大语言模型（LLM）的知识来自训练数据，存在两个天然限制：

1. **知识截止日期**：训练完成后就不再更新，不知道最新发生的事情
2. **不了解你的私有数据**：你的公司文档、个人笔记、业务数据，模型完全不知道

如果直接问模型"光光和东东是谁"，它当然不知道——因为这是你私有的故事文档。

### RAG 的解决思路

**RAG（Retrieval-Augmented Generation，检索增强生成）** 的核心思路很简单：

> **不需要重新训练模型，只需要在提问时，先从知识库里检索相关内容，把它塞进提示词，再让模型回答。**

```
没有 RAG：
  用户提问 ─────────────────────────────> LLM 回答（只凭训练知识）

有了 RAG：
  用户提问 ──> 检索知识库 ──> 找到相关片段 ──> 拼入提示词 ──> LLM 回答
                                                 ↑
                                           AI 有了"参考资料"
```

RAG 的名字就是三个步骤的缩写：
- **R（Retrieval）检索**：从知识库中找出与问题最相关的内容
- **A（Augmented）增强**：把检索到的内容注入到提示词中，增强 AI 的上下文
- **G（Generation）生成**：AI 基于增强后的提示词生成最终回答

---

## 二、核心概念：向量与语义搜索

### 为什么不能用普通的关键词搜索？

关键词搜索（like 搜索）只能匹配字面相同的词。比如：

- 问题：`"光光和东东的友谊"`
- 文档：`"他们互相学习，共同成长"` ← 没有"友谊"这个词，但内容高度相关

RAG 需要的是**语义搜索**：理解"意思相近"，而不只是"词语相同"。

### 嵌入模型（Embedding Model）

嵌入模型能把一段文字转换成一个**高维向量（一组数字）**，语义相近的文字，转换出来的向量在空间中也会彼此靠近。

```
"光光喜欢踢足球"  → [0.23, -0.81, 0.44, 0.12, ...]  ← 向量A
"光光在球场上奔跑" → [0.21, -0.79, 0.46, 0.14, ...]  ← 向量B（与A很接近）
"东东喜欢读书画画" → [-0.34, 0.52, -0.21, 0.67, ...]  ← 向量C（与A、B距离较远）
```

这种"距离"可以用**余弦相似度**来衡量：值越接近 1，表示语义越相似。

### 向量数据库（Vector Store）

向量数据库专门用来存储和检索向量：
1. **存入**：把所有文档通过嵌入模型转成向量，存入向量数据库
2. **查询**：把用户问题也转成向量，在数据库中找出"最近的"几个向量，返回对应的文档

本案例用的是 `MemoryVectorStore`——最简单的内存向量存储，数据存在内存中，进程结束后消失。实际生产中会用持久化的向量数据库（如 Chroma、Pinecone、Milvus 等）。

---

## 三、RAG 完整工作流程

```
【离线阶段：建立知识库】

原始文档
  └── 嵌入模型（text-embedding-v3）
       └── 每段文档 → 向量
            └── 存入向量数据库（MemoryVectorStore）


【在线阶段：回答用户问题】

用户提问："东东和光光是怎么成为朋友的？"
  │
  ├─ 第一步：检索（Retrieval）
  │    └── 问题 → 嵌入模型 → 问题向量
  │         └── 向量数据库中找余弦相似度最高的 k=3 个文档
  │
  ├─ 第二步：增强（Augmented）
  │    └── 把 3 个文档片段拼入提示词：
  │         "基于以下故事片段回答问题：[片段1]...[片段2]...[片段3]..."
  │
  └─ 第三步：生成（Generation）
       └── 增强后的提示词 → LLM（qwen-coder-turbo）→ 最终回答
```

---

## 四、代码逐段解析（`hello-rag.mjs`）

### 4.1 两个模型：LLM + 嵌入模型

```js
// 语言模型：负责最终生成回答
const model = new ChatOpenAI({
  temperature: 0,
  model: process.env.MODEL_NAME,          // qwen-coder-turbo
  ...
});

// 嵌入模型：负责把文字转成向量
const embeddings = new OpenAIEmbeddings({
  model: process.env.EMBEDDINGS_MODEL_NAME,  // text-embedding-v3
  ...
});
```

RAG 需要**两个不同的模型**，分工不同：

| 模型 | 用途 | 本案例 |
|------|------|--------|
| **嵌入模型** | 把文字变成向量，用于相似度搜索 | `text-embedding-v3` |
| **语言模型** | 理解问题，基于上下文生成回答 | `qwen-coder-turbo` |

`temperature: 0` 让语言模型的回答更确定、不随机，适合基于文档的问答场景。

---

### 4.2 知识库：Document 列表

```js
const documents = [
  new Document({
    pageContent: `光光是一个活泼开朗的小男孩...`,
    metadata: { 
      chapter: 1, 
      character: "光光", 
      type: "角色介绍", 
      mood: "活泼" 
    },
  }),
  // ... 7 个文档，每个是故事的一个章节
];
```

`Document` 有两个字段：

| 字段 | 说明 |
|------|------|
| `pageContent` | 文档的实际文本内容，这部分会被嵌入成向量 |
| `metadata` | 附带的结构化元数据，不参与向量化，但可用于过滤 |

本案例的知识库是一个 7 章节的儿童故事，讲光光和东东的友谊。

---

### 4.3 建立向量存储 + 获取检索器

```js
// 把 7 个文档全部向量化后存入内存向量数据库
const vectorStore = await MemoryVectorStore.fromDocuments(
  documents,
  embeddings,
);

// 创建检索器，k=3 表示每次检索返回最相似的 3 个文档
const retriever = vectorStore.asRetriever({ k: 3 });
```

`fromDocuments` 做了两件事：
1. 对每个 `Document` 的 `pageContent` 调用嵌入模型，生成向量
2. 把"文档 + 向量"的对应关系存入内存

`k: 3` 是一个关键参数：
- k 太小 → 可能漏掉相关内容，AI 回答不完整
- k 太大 → 塞入太多不相关内容，干扰 AI 判断，同时增加 token 消耗

---

### 4.4 检索：找最相关的文档

```js
// 检索器接收问题，返回最相关的 k 个文档
const retrievedDocs = await retriever.invoke(question);

// 同时用 similaritySearchWithScore 拿到相似度分数（用于观察）
const scoredResults = await vectorStore.similaritySearchWithScore(question, 3);
```

`retriever.invoke(question)` 内部做了：
1. 把 `question` 通过嵌入模型转成向量
2. 和向量数据库中所有文档的向量计算余弦相似度
3. 返回相似度最高的 3 个文档

代码里还额外调用了 `similaritySearchWithScore` 来打印每个文档的相似度分数，方便理解检索效果：

```js
// 相似度计算（MemoryVectorStore 返回的是"距离"，1-距离 = 相似度）
const similarity = score !== null ? (1 - score).toFixed(4) : "N/A";
```

> **注意**：`MemoryVectorStore` 返回的 `score` 是"距离"（越小越相似），
> 所以用 `1 - score` 换算成"相似度"（越大越相似，最大为 1）。

---

### 4.5 增强：拼装提示词

```js
// 把检索到的 3 个文档片段拼成上下文字符串
const context = retrievedDocs
  .map((doc, i) => `[片段${i + 1}]\n${doc.pageContent}`)
  .join("\n\n━━━━━\n\n");

// 构建包含上下文的完整提示词
const prompt = `你是一个讲友情故事的老师。基于以下故事片段回答问题，用温暖生动的语言。如果故事中没有提到，就说"这个故事里还没有提到这个细节"。

故事片段:
${context}

问题: ${question}

老师的回答:`;
```

这是 RAG 的核心步骤——**把检索到的文档片段注入提示词**。

提示词的设计技巧：
- **明确角色**：`"你是一个讲友情故事的老师"` → 控制回答风格
- **指定依据**：`"基于以下故事片段"` → 让 AI 优先用检索内容而非自己的训练知识
- **兜底处理**：`"如果故事中没有提到，就说..."` → 避免 AI 胡编乱造（幻觉）

---

### 4.6 生成：让 LLM 回答

```js
const response = await model.invoke(prompt);
console.log(response.content);
```

这里直接用 `model.invoke(prompt)` 而不是走 Agent 循环——因为 RAG 的核心逻辑（检索 + 拼提示词）已经在上面手动完成了，最后只需要让模型基于增强后的提示词生成回答。

---

## 五、完整执行流程图

以 `"东东和光光是怎么成为朋友的？"` 为例：

```
1. 离线准备（程序启动时）
   ├── 文档1（章节1：光光介绍）── embedding ──> 向量1
   ├── 文档2（章节2：东东介绍）── embedding ──> 向量2
   ├── 文档3（章节3：邀请参赛）── embedding ──> 向量3
   ├── 文档4（章节4：练习足球）── embedding ──> 向量4
   ├── 文档5（章节5：比赛获胜）── embedding ──> 向量5
   ├── 文档6（章节6：互相学习）── embedding ──> 向量6
   └── 文档7（章节7：多年后）── embedding ──> 向量7
                          ↓
                  存入 MemoryVectorStore

2. 在线检索
   "东东和光光是怎么成为朋友的？" ── embedding ──> 问题向量
                          ↓
      与 7 个文档向量计算余弦相似度：
        文档1：0.6823  文档2：0.7241  文档3：0.8912  ← 最高
        文档4：0.8654  ← 次高       文档5：0.8201  ← 第三
        文档6：0.7456  文档7：0.6891
                          ↓
             返回 top-3：文档3、文档4、文档5

3. 增强提示词
   [片段1] 有一天，学校要举办一场足球比赛...
   [片段2] 接下来的日子里，光光每天放学后...
   [片段3] 比赛那天终于到了，光光和东东一起...
   + 原始问题 → 拼成完整 prompt

4. 生成回答
   → LLM 基于 3 个故事片段，用温暖的语言回答了问题
```

---

## 六、关键概念速查

| 概念 | 说明 | 本案例 |
|------|------|--------|
| **Embedding（嵌入）** | 把文字转成数字向量，捕捉语义 | `text-embedding-v3` |
| **Vector Store（向量数据库）** | 存储并检索向量的数据库 | `MemoryVectorStore`（内存，临时） |
| **Retriever（检索器）** | 封装了"问题 → 向量 → 查相似文档"的查询接口 | `vectorStore.asRetriever({ k: 3 })` |
| **Document（文档）** | RAG 知识库的基本单元，含内容 + 元数据 | 7 个故事章节 |
| **k（Top-K）** | 每次检索返回多少个最相关的文档 | `k: 3` |
| **余弦相似度** | 衡量两个向量的相似程度，越接近 1 越相似 | 用 `1 - distance` 换算 |
| **Context（上下文）** | 检索到的文档片段，被注入提示词 | 3 个故事片段拼成的字符串 |
| **Hallucination（幻觉）** | AI 编造不存在内容 | 用"如果没提到就说没有"来抑制 |

---

## 七、RAG vs 直接问 LLM

| | 直接问 LLM | 使用 RAG |
|-|-----------|---------|
| **知识来源** | 仅训练数据 | 训练数据 + 你的私有文档 |
| **私有数据** | 不支持 | 支持 |
| **最新信息** | 受截止日期限制 | 只要更新知识库即可 |
| **幻觉风险** | 较高（凭空编造） | 较低（有文档可参考） |
| **可解释性** | 不知道依据是什么 | 可以看到引用了哪些片段 |
| **成本** | 低 | 需要额外的 embedding + 向量存储 |
| **适合场景** | 通用问答、创作 | 文档问答、企业知识库、客服机器人 |

---

## 八、`MemoryVectorStore` 的局限性与下一步

本案例用的 `MemoryVectorStore` 是最简单的向量存储：

- **优点**：零配置，立刻可用，适合学习和原型验证
- **缺点**：数据在内存中，程序重启后消失；不适合大量文档；无法持久化

实际项目中，会把 `MemoryVectorStore` 替换成持久化的向量数据库：

```js
// 学习阶段（本案例）
const vectorStore = await MemoryVectorStore.fromDocuments(documents, embeddings);

// 生产阶段（示例）
import { Chroma } from "@langchain/community/vectorstores/chroma";
const vectorStore = await Chroma.fromDocuments(documents, embeddings, {
  collectionName: "my-rag-docs",
});
// 下次直接加载，无需重新 embedding
const vectorStore = await Chroma.fromExistingCollection(embeddings, {
  collectionName: "my-rag-docs",
});
```

RAG 的学习路径：

```
① MemoryVectorStore（本案例：理解原理）
  ↓
② 持久化向量数据库（Chroma / Pinecone / Milvus）
  ↓
③ 真实文档加载（PDF / Word / 网页 → 分块 → 向量化）
  ↓
④ 高级检索（混合检索、重排序、多路召回）
  ↓
⑤ RAG + Agent 结合（工具调用 + 知识检索）
```
