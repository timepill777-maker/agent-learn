# RAG 进阶：Loader、Splitter 与 Token 计算

> 本文档基于三个案例文件：`src/loader-and-splitter.mjs`、`src/loader-and-splitter2.mjs`、`src/tiktoken-test.mjs`，
> 在 [01-hello-rag-解析.md](./01-hello-rag-解析.md) 的基础上，深入讲解真实 RAG 场景中的文档加载、分块与 Token 计量。

---

## 一、为什么需要 Loader 和 Splitter

### 01 文档的局限

在 `hello-rag.mjs` 中，知识库是这样创建的：

```js
const documents = [
  new Document({ pageContent: `光光是一个活泼开朗的小男孩...` }),
  new Document({ pageContent: `东东是一个安静内向的小男孩...` }),
  // ...手动写死的 7 个片段
];
```

这种方式只适合演示原理，现实中不可能手动把几百页 PDF 或几十个网页一段段复制进代码。

### 真实知识库的样子

现实中，知识可能来自各种地方：

```
知识来源                   工具
──────────────────────────────────────────
网页 / 掘金文章            CheerioWebBaseLoader
PDF 文档                   PDFLoader
Word 文档                  DocxLoader
Markdown 文件              TextLoader
YouTube 视频字幕           YoutubeLoader
Notion 数据库              NotionLoader
...
```

这些来源都需要对应的 **Loader** 把内容提取出来，统一转换成 LangChain 能处理的 `Document` 对象。

### 文档太大怎么办？

即使成功把文档加载进来，它往往也太大——一篇掘金文章可能有几千字。直接把整篇文章塞进向量数据库有两个问题：

1. **检索精度下降**：向量是对整段文字语义的"平均"，文档越长，向量越模糊，找出来的结果越不准
2. **超出上下文窗口**：把太长的文档塞进提示词可能超出模型的 token 限制

解决办法就是 **Splitter（分割器）**：把大文档切成一个个小块（chunk），每个 chunk 单独向量化、单独存储、单独检索。

---

## 二、Document Loader（文档加载器）

### CheerioWebBaseLoader

本案例用的是 `CheerioWebBaseLoader`，它的工作原理：

```
网页 URL
  │
  ├─ 1. 发送 HTTP 请求，获取网页 HTML
  │
  ├─ 2. 用 Cheerio（类似 jQuery）解析 HTML
  │
  ├─ 3. 按 selector 提取指定区域的文本
  │
  └─ 返回 Document 对象（pageContent = 提取的文本, metadata = 页面信息）
```

```js
const cheerioLoader = new CheerioWebBaseLoader(
  "https://juejin.cn/post/7233327509919547452",  // 目标网页 URL
  {
    selector: '.main-area p'  // CSS 选择器：只提取文章正文区的 <p> 标签
  }
);

const documents = await cheerioLoader.load();
// documents 是一个数组，通常只有 1 个元素（整篇文章）
// documents[0].pageContent = 所有 <p> 标签的文本拼接
// documents[0].metadata   = { source: "https://...", loc: {...} }
```

**selector 的作用**：网页上有很多噪音（导航栏、广告、评论区），通过 CSS 选择器只取正文区，大幅提高数据质量。

| 不用 selector | 用 selector |
|--------------|-------------|
| 导航栏 + 正文 + 广告 + 评论 + 页脚 | 只有正文 |
| 大量噪音影响检索质量 | 干净的知识内容 |

### 其他常见 Loader

LangChain 社区提供了大量开箱即用的 Loader：

| Loader | 用途 | 包 |
|--------|------|----|
| `CheerioWebBaseLoader` | 抓取网页正文 | `@langchain/community` |
| `PDFLoader` | 解析 PDF 文件 | `@langchain/community` |
| `DocxLoader` | 解析 Word 文档 | `@langchain/community` |
| `TextLoader` | 读取纯文本 / Markdown | `langchain` |
| `CSVLoader` | 读取 CSV 表格 | `@langchain/community` |
| `DirectoryLoader` | 批量加载整个目录的文件 | `langchain` |
| `YoutubeLoader` | 获取 YouTube 字幕 | `@langchain/community` |

所有 Loader 都实现同一个接口，调用 `.load()` 后返回 `Document[]`，下游的 Splitter 和向量化流程完全不需要关心数据来自哪里。

---

## 三、Text Splitter（文本分割器）

### 为什么要分块？

```
原始文档（一篇掘金文章，3000 字）
     ↓ 直接向量化
  一个向量（对整篇文章语义的"平均"）

问题："这篇文章提到了哪些性能优化手段？"
检索结果：这一个向量（无论问什么都返回同一篇文章）
→ 精度低，无法定位到文章的具体段落
```

```
原始文档（3000 字）
     ↓ 分割成 10 个 chunk（每个约 300 字）
  10 个向量（每个向量精确描述一小段语义）

问题："这篇文章提到了哪些性能优化手段？"
检索结果：第 4、7 块（专门讲性能优化的段落）
→ 精度高，定位准确
```

### RecursiveCharacterTextSplitter

这是 LangChain 中最推荐的通用分割器，基本上直接用它就行。

```js
const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 500,    // 每个 chunk 最多 500 个字符
  chunkOverlap: 50,  // 相邻 chunk 之间重叠 50 个字符
  separators: ["。", "！", "？"],  // 优先按这些符号分割
});
```

#### 三大参数详解

**1. `chunkSize`：块的最大字符数**

控制每个 chunk 的上限大小。不是说每个 chunk 恰好这么长，而是尽量不超过这个值。

```
chunkSize: 500 字符

文本: "第一句话。第二句话。...（600字）"
→ 在 500 字附近找到合适的分割点（句号），切成两块
```

**2. `chunkOverlap`：相邻块的重叠字符数**

这是为了保证**语义连贯性**：一段话的前半句在 chunk A 的末尾，后半句在 chunk B 的开头，如果完全切断，单独检索到任一块可能语义不完整。有了重叠区，两块都包含这段过渡内容。

```
chunkOverlap: 50

chunk A: [...前450字...【最后50字：这是过渡内容】]
chunk B: [【这是过渡内容】...后450字...]
                    ↑ 重叠区，两个 chunk 都有
```

**3. `separators`：分割优先级列表**

"递归"的含义：按优先级依次尝试分割符，能切开就用这个分割符，切不开（文本仍然超出 chunkSize）就换下一个。

```
默认 separators（对英文）: ["\n\n", "\n", " ", ""]
中文场景推荐:              ["。", "！", "？"]

优先级示意：
  1. 先按"。"切 → 切完后如果块还是太大
  2. 再按"！"切 → 还是太大
  3. 按"？"切   → 还是太大
  4. 强制按字符数截断
```

#### 分割策略图示

```
原始文本（800字）

  ┌────────────────────────────────────────────┐
  │ 第一段（200字）。第二段（300字）。第三段（300字）。 │
  └────────────────────────────────────────────┘
                        ↓ chunkSize=500, separators=["。"]

  ┌──────────────────────┐   ┌──────────────────────────┐
  │ chunk1               │   │ chunk2                    │
  │ 第一段（200字）。      │   │ 【重叠50字】第二段后半部分。 │
  │ 第二段前半部分（300字）│   │ 第三段（300字）。           │
  └──────────────────────┘   └──────────────────────────┘
           ↑                          ↑
        490字（不超过500）          460字（不超过500）
```

---

## 四、Token 是什么

### 字符 ≠ Token

LLM 不是逐字符处理文字的，而是把文字先拆成 **Token（词元）** 再处理。Token 是模型能识别的最小语言单位，可能是：

- 一个单词：`apple` → 1 个 token
- 一个词的一部分：`pineapple` → 3 个 token（`pine` + `apple` 可能拆开）
- 一个中文字：`苹` → 1-3 个 token

### tiktoken 实验

`tiktoken-test.mjs` 用 `js-tiktoken` 库来验证这一点：

```js
import { getEncoding, getEncodingNameForModel } from "js-tiktoken";

// GPT-4 使用的编码方案叫 cl100k_base
const encodingName = getEncodingNameForModel("gpt-4");  // → "cl100k_base"

const enc = getEncoding("cl100k_base");

enc.encode("apple").length      // → 1 个 token
enc.encode("pineapple").length  // → 3 个 token
enc.encode("苹果").length       // → 3 个 token（2个中文字 = 3 token）
enc.encode("吃饭").length       // → 3 个 token
enc.encode("一二三").length     // → 3 个 token（每个汉字约 1.5 token）
```

实验结果对比：

| 文字 | 字符数 | Token 数 | Token/字符 |
|------|--------|----------|-----------|
| `apple` | 5 | 1 | 0.2 |
| `pineapple` | 9 | 3 | 0.33 |
| `苹果` | 2 | 3 | 1.5 |
| `吃饭` | 2 | 3 | 1.5 |
| `一二三` | 3 | 3 | 1.0 |

### 为什么中文比英文"贵"

这和 LLM 的训练数据分布有关：

- 英文语料占训练数据的大头，模型的词表对英文词汇有很好的覆盖，常见英文单词直接是 1 个 token
- 中文语料相对少，词表中中文的粒度更细，很多中文字无法组合成"高频词元"，只能按单字或字节拆分

```
英文: "The quick brown fox" = 4 个 token（每词约 1 token）
中文: "敏捷的棕色狐狸"       = 约 10 个 token（每字约 1.5 token）

→ 表达相同的意思，中文消耗的 token 约是英文的 2~3 倍
```

### Token 为什么重要

Token 数量直接影响两件事：

| 影响 | 说明 |
|------|------|
| **费用** | LLM API 按 token 计费，中文项目成本更高 |
| **上下文窗口限制** | 每个模型有最大 token 数（如 GPT-4 Turbo 128K），超出则截断 |
| **chunkSize 的换算** | 设置 `chunkSize=500` 是字符数，实际 token 数不同，中文约 500*1.5=750 token |

---

## 五、完整 RAG 流程更新

加入 Loader 和 Splitter 后，RAG 的完整流程升级为 6 步：

```
【离线阶段：建立知识库】

步骤 1：加载（Load）
  各种来源（网页/PDF/Word）
    └── Loader（CheerioWebBaseLoader 等）
         └── Document[]（原始大文档）

步骤 2：分块（Split）
  Document[]（原始大文档）
    └── RecursiveCharacterTextSplitter
         └── Document[]（小 chunk，每个 400~500 字符）

步骤 3：向量化（Embed）
  每个 chunk 的 pageContent
    └── 嵌入模型（text-embedding-v3）
         └── 向量（一组浮点数）

步骤 4：存储（Store）
  chunk + 对应向量
    └── 向量数据库（MemoryVectorStore / Chroma / ...）


【在线阶段：回答用户问题】

步骤 5：检索（Retrieve）
  用户问题 → 嵌入模型 → 问题向量
    └── 在向量数据库中找最相似的 k 个 chunk

步骤 6：生成（Generate）
  检索到的 k 个 chunk + 用户问题 → 拼入提示词
    └── LLM → 最终回答
```

与 `hello-rag.mjs` 相比，新增了**步骤 1（Load）** 和**步骤 2（Split）**，其余环节完全相同。

---

## 六、代码逐段解析

### 6.1 `loader-and-splitter.mjs`（基础版：加载 + 分块）

```js
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

// Step 1：加载网页，selector 只取文章正文的 <p> 标签
const cheerioLoader = new CheerioWebBaseLoader(
  "https://juejin.cn/post/7233327509919547452",
  { selector: '.main-area p' }
);
const documents = await cheerioLoader.load();
// documents.length === 1（整篇文章是一个大 Document）

// Step 2：分割成小 chunk
const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 400,       // 每块最多 400 字符
  chunkOverlap: 50,     // 相邻块重叠 50 字符，保证语义连贯
  separators: ["。","！","？"],  // 优先按中文句号分割
});
const splitDocuments = await textSplitter.splitDocuments(documents);

console.log(splitDocuments);
// → Document[] 数组，每个元素是一个小 chunk
// → 每个 chunk 的 metadata 继承自原始 Document，并额外加上位置信息
```

这是最简洁的演示：**只做加载 + 分块，验证分割效果**，不接向量化和检索。

### 6.2 `loader-and-splitter2.mjs`（完整版：接入完整 RAG 流程）

```js
// Step 1：加载网页（同上，selector 只取正文 p 标签）
const cheerioLoader = new CheerioWebBaseLoader(
  "https://juejin.cn/post/7233327509919547452",
  { selector: '.main-area p' }
);
const documents = await cheerioLoader.load();

// 断言验证：确认 loader 只返回了 1 个大文档
console.assert(documents.length === 1);
console.log(`Total characters: ${documents[0].pageContent.length}`);

// Step 2：分块（chunkSize 从 400 调大到 500，更多上下文）
const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 500,
  chunkOverlap: 50,
  separators: ["。", "！", "？"],
});
const splitDocuments = await textSplitter.splitDocuments(documents);

console.log(`文档分割完成，共 ${splitDocuments.length} 个分块`);

// Step 3+4：向量化 + 存入内存向量数据库（和 hello-rag.mjs 完全相同）
const vectorStore = await MemoryVectorStore.fromDocuments(
  splitDocuments,
  embeddings,
);

// Step 5：检索 + 获取相似度分数
const scoredResults = await vectorStore.similaritySearchWithScore(question, 2);
// scoredResults 格式：[[doc1, score1], [doc2, score2]]

// 注意：MemoryVectorStore 返回的 score 是"距离"，1-score = 相似度
const similarity = (1 - score).toFixed(4);

// Step 6：拼提示词 + 调用 LLM
const context = retrievedDocs
  .map((doc, i) => `[片段${i + 1}]\n${doc.pageContent}`)
  .join("\n\n━━━━━\n\n");

const prompt = `你是一个文章辅助阅读助手，根据文章内容来解答：

文章内容：
${context}

问题: ${question}

你的回答:`;

const response = await model.invoke(prompt);
```

这个文件是 `loader-and-splitter.mjs` 的升级版，证明**分块后的文档可以直接接入 RAG 流程**，和手写文档的用法完全一样。

### 6.3 `tiktoken-test.mjs`（Token 计数实验）

```js
import { getEncoding, getEncodingNameForModel } from "js-tiktoken";

// 查询模型使用的编码方案
const encodingName = getEncodingNameForModel("gpt-4");
// → "cl100k_base"（GPT-3.5/4 系列都用这个）

// 获取编码器
const enc = getEncoding("cl100k_base");

// encode() 返回 token ID 数组，.length 就是 token 数
enc.encode("apple").length      // 1
enc.encode("pineapple").length  // 3（pine + apple + 边界）
enc.encode("苹果").length       // 3（两个汉字 = 3 个 token）
enc.encode("吃饭").length       // 3
enc.encode("一二三").length     // 3（三个汉字 = 3 个 token）
```

这个实验的核心洞察：**中文不是"一字一 token"**，实际上平均 1 个汉字约消耗 1.5 个 token。

---

## 七、关键参数调优指南

### chunkSize：块的大小怎么选？

| chunkSize | 适合场景 | 注意事项 |
|-----------|---------|----------|
| 200~400 字符 | 问题很具体，需要精确定位到某一句 | 可能切断完整语义，上下文不足 |
| 400~600 字符 | 通用场景，大多数问答任务 | 均衡选择，**推荐起点** |
| 600~1000 字符 | 问题需要较多上下文才能回答 | 检索精度下降，token 消耗增加 |
| >1000 字符 | 几乎不推荐 | 向量语义太模糊，检索效果很差 |

> 规则：先用 400~500 试，根据实际检索效果调整。

### chunkOverlap：重叠多少合适？

一般设为 `chunkSize` 的 **10%~20%**：

```
chunkSize=500 → chunkOverlap=50~100
chunkSize=400 → chunkOverlap=40~80
```

- 太小（<5%）：相邻 chunk 衔接处语义断裂
- 太大（>30%）：大量重复内容，向量数据库冗余，token 浪费

### k 值：每次检索返回多少 chunk？

| k 值 | 效果 | 问题 |
|------|------|------|
| 1~2 | 精准，提示词短 | 可能漏掉相关内容 |
| 3~5 | 均衡，**通常推荐** | — |
| >5 | 覆盖全面 | 提示词变长，token 消耗大，容易引入噪音 |

> 规则：`k` 越大，token 消耗越多，回答的"干扰"也越多。先用 k=3，效果不好再调。

### 三个参数的连锁关系

```
chunkSize ↓ → 块更小 → 检索精度 ↑ → 但需要更大的 k → token 消耗 ↑
chunkSize ↑ → 块更大 → 上下文更完整 → 检索精度 ↓

chunkOverlap ↑ → 语义连贯性 ↑ → 但存储量 ↑，存在重复 chunk

k ↑ → 检索覆盖 ↑ → 但 prompt 变长 → token 消耗 ↑，可能引入噪音
```

没有绝对最优解，需要根据具体场景和文档特点反复测试。

---

## 八、概念速查

| 概念 | 说明 | 本案例 |
|------|------|--------|
| **Loader** | 从各种来源提取内容，转为 `Document` | `CheerioWebBaseLoader`（网页） |
| **selector** | CSS 选择器，指定 Loader 只提取网页特定区域 | `.main-area p`（掘金正文段落） |
| **Splitter** | 把大文档切成小 chunk | `RecursiveCharacterTextSplitter` |
| **chunkSize** | 每个 chunk 的最大字符数 | 400~500 |
| **chunkOverlap** | 相邻 chunk 的重叠字符数，保证语义连续 | 50 |
| **separators** | 分割优先级列表，优先按这些符号分割 | `["。","！","？"]` |
| **Token** | LLM 处理的最小语言单位，不等于字符 | 中文约 1.5 token/字 |
| **cl100k_base** | GPT-3.5/4 系列使用的 tokenizer 编码方案 | `js-tiktoken` |
| **tiktoken** | OpenAI 官方的 token 计数工具 | `getEncoding("cl100k_base")` |

---

## 九、与 01 文档的关系

```
hello-rag.mjs（01 文档）
  └── 知识库：手写 Document[] ←── 适合学习 RAG 原理
  └── 不涉及 Loader / Splitter

loader-and-splitter.mjs + loader-and-splitter2.mjs（本文档）
  └── 知识库：网页 → Loader → Splitter → Document[] ←── 更接近生产实际
  └── 向量化、检索、生成步骤完全相同

学习路径：
  ① 手写文档（hello-rag.mjs）  →  理解 RAG 原理
        ↓
  ② 真实来源（本文档案例）      →  理解 Loader + Splitter
        ↓
  ③ 持久化向量数据库            →  Chroma / Pinecone
        ↓
  ④ 高级检索                   →  混合检索、重排序
        ↓
  ⑤ RAG + Agent                →  工具调用 + 知识检索
```
