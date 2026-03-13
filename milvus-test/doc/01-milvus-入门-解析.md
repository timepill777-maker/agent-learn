# Milvus 入门：向量数据库的核心概念与 CRUD 操作

> 本文档基于 `src/` 下的 5 个案例文件，系统梳理 Milvus 的本地部署、核心概念、增删改查以及接入 RAG 的完整流程。
> 前置知识：建议先阅读 [rag-test/doc/01-hello-rag-解析.md](../../rag-test/doc/01-hello-rag-解析.md) 了解向量数据库的基本原理。

---

## 一、Milvus 是什么

### 从 MemoryVectorStore 到 Milvus

在 `hello-rag.mjs` 中，我们用 `MemoryVectorStore` 来存储向量：

```js
const vectorStore = await MemoryVectorStore.fromDocuments(documents, embeddings);
// 数据只在内存里，程序重启后全部消失
```

这对学习原理够用，但生产中不可接受。**Milvus** 是一个专为向量检索设计的开源数据库，解决了以下问题：

| 对比项 | MemoryVectorStore | Milvus |
|--------|------------------|--------|
| **持久化** | 不支持，重启即消失 | 支持，数据落盘 |
| **数据量** | 受内存限制，适合小规模 | 支持亿级向量 |
| **检索性能** | 暴力遍历，数据多则慢 | 专用索引（IVF/HNSW 等），毫秒级 |
| **过滤查询** | 不支持 | 支持字段过滤（metadata 过滤） |
| **多集合管理** | 无 | 支持多个 Collection 独立管理 |
| **适合场景** | 学习 / 原型验证 | 生产环境 / 大规模应用 |

### Milvus 的定位

```
传统数据库（MySQL / PostgreSQL）
  └── 擅长精确查询：id = 123, name = "张三"
  └── 不擅长语义搜索

向量数据库（Milvus / Pinecone / Chroma）
  └── 擅长相似度检索："找出语义最接近这句话的 Top-K 条记录"
  └── 底层存储的是向量（一组浮点数），按距离/相似度排序检索

```

---

## 二、本地部署

### 2.1 安装 Docker

Milvus 以容器方式运行，需要先安装 Docker Desktop。

### 2.2 下载 Docker Compose 配置

从 Milvus 官方 GitHub 下载对应版本的 `docker-compose.yml`：

```
https://github.com/milvus-io/milvus/releases
```

在 Assets 中找 `milvus-standalone-docker-compose.yml`，下载后重命名为 `docker-compose.yml`。

### 2.3 启动 Milvus

```bash
# 在 docker-compose.yml 所在目录执行
docker compose up -d

# 验证是否启动成功
docker ps
# 应该看到 milvus-standalone、milvus-etcd、milvus-minio 三个容器
```

Milvus 默认监听两个端口：

| 端口 | 用途 |
|------|------|
| **19530** | gRPC 接口，Node.js SDK 连接此端口 |
| **9091** | HTTP 接口 / 健康检查 |

### 2.4 安装 Node.js SDK

```bash
pnpm install @zilliz/milvus2-sdk-node
```

连接 Milvus：

```js
import { MilvusClient } from '@zilliz/milvus2-sdk-node';

const client = new MilvusClient({
  address: 'localhost:19530'  // 默认端口
});

await client.connectPromise;  // 等待连接建立
```

### 2.5 Attu：Milvus 最好用的 GUI

**Attu** 是 Milvus 官方生态中最好的图形化管理工具，类似 MySQL 的 Navicat：

- 可视化查看所有 Collection 和数据
- 在界面上执行搜索、过滤、删除
- 查看索引状态和集合统计信息

安装方式：通过 Docker 启动 Attu，或使用 npm 安装桌面版。

```bash
# Docker 方式
docker run -p 8000:3000 \
  -e MILVUS_URL=localhost:19530 \
  zilliz/attu:latest
```

访问 `http://localhost:8000`，连接 `localhost:19530` 即可。

---

## 三、核心概念

### 3.1 概念对照表

Milvus 的概念可以和关系型数据库类比：

| Milvus 概念 | 类比 SQL | 说明 |
|-------------|---------|------|
| **Collection** | 表（Table） | 存储一类数据的容器 |
| **Field** | 列（Column） | 集合中的一个字段 |
| **Entity** | 行（Row） | 一条数据记录 |
| **Index** | 索引 | 加速向量搜索的数据结构 |
| **Partition** | 分区 | Collection 内的逻辑分组（可选） |

### 3.2 字段类型（DataType）

本案例的 `ai_diary` 集合用到了以下字段类型：

```js
fields: [
  { name: 'id',      data_type: DataType.VarChar,     max_length: 50,  is_primary_key: true },
  { name: 'vector',  data_type: DataType.FloatVector, dim: 1024 },        // ← 必须有一个向量字段
  { name: 'content', data_type: DataType.VarChar,     max_length: 5000 },
  { name: 'date',    data_type: DataType.VarChar,     max_length: 50 },
  { name: 'mood',    data_type: DataType.VarChar,     max_length: 50 },
  { name: 'tags',    data_type: DataType.Array,       element_type: DataType.VarChar, max_capacity: 10, max_length: 50 }
]
```

| 类型 | 说明 | 类比 SQL |
|------|------|---------|
| `VarChar` | 变长字符串，需指定 max_length | VARCHAR |
| `FloatVector` | 浮点向量，需指定维度 dim | 无对应 |
| `Int64` | 64 位整数 | BIGINT |
| `Float` | 单精度浮点数 | FLOAT |
| `Array` | 数组，需指定元素类型 | 无对应（或 JSON） |
| `Bool` | 布尔值 | BOOLEAN |

> **注意**：每个 Collection 必须有且只有一个 `FloatVector` 字段（向量字段），这是 Milvus 的核心。

### 3.3 主键（Primary Key）

Milvus 的主键通过 `is_primary_key: true` 指定，支持 `VarChar` 或 `Int64` 类型。本案例用字符串 id（如 `"diary_001"`），方便人工识别。

### 3.4 Index（索引）

**为什么要建索引？**

向量搜索的本质是在海量向量中找"最近邻"，暴力遍历复杂度是 O(n)，数据量大时极慢。索引通过预处理（聚类、树状结构等）把搜索复杂度降到 O(log n) 甚至更低。

```js
await client.createIndex({
  collection_name: COLLECTION_NAME,
  field_name: 'vector',          // 对哪个向量字段建索引
  index_type: IndexType.IVF_FLAT, // 索引算法
  metric_type: MetricType.COSINE, // 距离度量方式
  params: { nlist: 1024 }         // 索引参数
});
```

常用索引类型对比：

| 索引类型 | 原理 | 特点 |
|---------|------|------|
| **IVF_FLAT** | 倒排文件 + 精确计算 | 精度高，数据量中等时推荐 |
| **IVF_SQ8** | 倒排文件 + 量化压缩 | 内存占用小，精度略低 |
| **HNSW** | 分层图结构 | 查询速度极快，内存占用大 |
| **FLAT** | 暴力遍历 | 精度 100%，数据量小时用 |

距离度量方式：

| 度量类型 | 说明 | 适合场景 |
|---------|------|---------|
| **COSINE** | 余弦相似度，衡量方向 | 文本语义搜索（推荐） |
| **L2** | 欧氏距离，衡量空间距离 | 图像特征向量 |
| **IP** | 内积，适合归一化向量 | 推荐系统 |

### 3.5 Load Collection（加载集合）

```js
await client.loadCollection({ collection_name: COLLECTION_NAME });
```

这一步容易被忽略但**必不可少**：Milvus 的数据平时存在磁盘上，搜索前必须把集合加载到内存，否则 search 会报错。

```
磁盘（持久化存储）─── loadCollection() ───> 内存（可搜索状态）
```

---

## 四、数据插入（insert.mjs）

### 完整流程

```
Step 1: 创建集合（createCollection）
  └── 定义 Schema：字段名、类型、主键、向量维度

Step 2: 创建索引（createIndex）
  └── 指定向量字段、索引算法、距离度量方式

Step 3: 加载集合（loadCollection）
  └── 把集合从磁盘加载到内存，才能执行搜索

Step 4: 向量化（embeddings.embedQuery）
  └── 用嵌入模型把每条日记的文本转成 1024 维向量

Step 5: 插入数据（client.insert）
  └── 把"文本字段 + 向量字段"一起写入 Milvus
```

### 为什么要先建索引再 load？

```
建集合 → 写入数据 → 建索引 → 加载集合 → 搜索

如果在加载后再建索引，索引不会自动生效，需要重新 load。
建议顺序：createCollection → createIndex → loadCollection → insert
```

### 关键代码

```js
// 向量维度必须和嵌入模型输出一致
// text-embedding-v3 的输出维度是 1024
const VECTOR_DIM = 1024;

// 一次性对所有日记并行生成向量（Promise.all 并行执行，比串行快）
const diaryData = await Promise.all(
  diaryContents.map(async (diary) => ({
    ...diary,
    vector: await getEmbedding(diary.content)
  }))
);

// insert 接受一个对象数组，每个对象的 key 对应 Schema 中的 field name
const insertResult = await client.insert({
  collection_name: COLLECTION_NAME,
  data: diaryData
});
// insertResult.insert_cnt 是实际插入的条数
```

---

## 五、向量搜索（query.mjs）

### search 接口参数

```js
const searchResult = await client.search({
  collection_name: COLLECTION_NAME,
  vector: queryVector,                          // 问题的向量（1024 维浮点数组）
  limit: 2,                                     // 返回最相似的 Top-2 条
  metric_type: MetricType.COSINE,               // 必须和建索引时一致
  output_fields: ['id', 'content', 'date', 'mood', 'tags']  // 返回哪些字段
});
```

| 参数 | 说明 |
|------|------|
| `vector` | 查询向量，用嵌入模型把问题文本转成向量 |
| `limit` | 返回的最大结果数（Top-K） |
| `metric_type` | 距离度量，**必须和建索引时保持一致** |
| `output_fields` | 要返回的字段列表，不写则只返回 id 和 score |

### score 的含义

```js
searchResult.results.forEach((item) => {
  console.log(`Score: ${item.score.toFixed(4)}`);
  // COSINE 度量时，score 直接就是余弦相似度（0~1，越接近 1 越相似）
  // L2 度量时，score 是欧氏距离（越小越相似）
});
```

> **注意区别**：`MemoryVectorStore.similaritySearchWithScore` 返回的是"距离"（越小越好），
> 需要用 `1 - score` 换算成相似度。
> 而 **Milvus COSINE 搜索返回的 score 直接就是相似度**（越大越好），无需换算。

### 搜索流程

```
用户问题（文字）
  │
  ├─ embeddings.embedQuery(query)
  │         ↓
  │   问题向量（1024 维）
  │
  └─ client.search({ vector: queryVector, limit: 2 })
            ↓
      Milvus 在 ai_diary 集合中找余弦相似度最高的 2 条
            ↓
      返回带 score 的结果列表
```

---

## 六、更新与删除

### 6.1 更新（update.mjs）

**Milvus 没有传统意义的 UPDATE**。更新操作通过 `upsert`（"insert or update"）实现：

```
upsert 逻辑：
  如果主键已存在 → 删除旧记录，插入新记录
  如果主键不存在 → 直接插入新记录
```

```js
// 更新 diary_001 的内容和向量
const vector = await getEmbedding(updatedContent.content);  // 重新生成向量！
const updateData = { ...updatedContent, vector };

const result = await client.upsert({
  collection_name: COLLECTION_NAME,
  data: [updateData]
});
```

> **为什么必须重新生成向量？**
> 向量是对文本语义的数字表达。文本内容改变了，语义也变了，旧向量不再代表新内容。
> 如果只改文本字段而不更新向量，搜索时还会按旧语义来匹配，结果错误。

### 6.2 删除（delete.mjs）

Milvus 通过 **filter 表达式**来指定要删除的记录，支持三种方式：

**方式一：单条删除（按主键精确匹配）**

```js
await client.delete({
  collection_name: COLLECTION_NAME,
  filter: `id == "diary_005"`   // 字符串主键用双引号
});
```

**方式二：批量删除（主键 in 列表）**

```js
const idsStr = ['diary_002', 'diary_003'].map(id => `"${id}"`).join(', ');
await client.delete({
  collection_name: COLLECTION_NAME,
  filter: `id in [${idsStr}]`   // → id in ["diary_002", "diary_003"]
});
```

**方式三：条件删除（按普通字段过滤）**

```js
await client.delete({
  collection_name: COLLECTION_NAME,
  filter: `mood == "sad"`   // 删除所有 mood 为 "sad" 的记录
});
```

Filter 表达式语法速查：

| 操作 | 语法示例 | 说明 |
|------|---------|------|
| 等于 | `mood == "happy"` | 字符串需要双引号 |
| 不等于 | `mood != "sad"` | |
| 范围 | `score > 0.8` | 数值字段 |
| IN 列表 | `id in ["a", "b"]` | |
| AND | `mood == "happy" && date == "2026-01-10"` | |
| OR | `mood == "happy" \|\| mood == "excited"` | |

---

## 七、Milvus + RAG（rag.mjs）

### 与 MemoryVectorStore 版本的对比

`rag-test/src/hello-rag.mjs` 和 `milvus-test/src/rag.mjs` 都实现了 RAG，区别只在向量库：

```
hello-rag.mjs（MemoryVectorStore）：
  文档 → embedding → MemoryVectorStore.fromDocuments()
  检索：vectorStore.similaritySearchWithScore(question, k)

rag.mjs（Milvus）：
  文档 → embedding → client.insert()（提前写入 Milvus）
  检索：client.search({ vector: queryVector, limit: k })
```

RAG 5 步流程（Milvus 版）：

```
Step 1: 向量化问题
  question → embeddings.embedQuery() → queryVector（1024 维）

Step 2: Milvus 向量搜索
  client.search({ vector: queryVector, limit: 2 })
  → 返回相似度最高的 2 条日记（含 score 和所有字段）

Step 3: 构建上下文
  把检索到的 2 条日记格式化成字符串（含日期、心情、标签、内容）

Step 4: 构建 prompt
  "你是一个温暖贴心的 AI 日记助手。根据以下日记内容回答问题..."
  + 日记上下文 + 用户问题

Step 5: LLM 生成回答
  model.invoke(prompt) → 温暖的自然语言回答
```

### 为什么 Milvus 更适合生产 RAG？

```
MemoryVectorStore（学习用）：
  每次启动程序都要重新 embedding 所有文档（耗时、费钱）
  程序重启后知识库消失，无法累积

Milvus（生产用）：
  向量只需 embedding 一次，写入后永久保存
  程序启动时直接连接已有集合，立即可搜索
  知识库可以随时增量添加新内容（insert 新记录）
  支持过滤：search 时加 filter 条件，只在特定子集中搜索
```

---

## 八、完整架构图

```
【知识库构建（离线，一次性）】

日记数据（文本）
  │
  ├── embeddings.embedQuery(content)
  │         ↓
  │   向量（1024 维浮点数组）
  │
  └── client.insert({ data: [{...fields, vector}] })
              ↓
        Milvus ai_diary 集合（持久化存储）


【RAG 问答（在线，每次查询）】

用户问题
  │
  ├─ Step1: embeddings.embedQuery(question) → 问题向量
  │
  ├─ Step2: client.search({ vector, limit: 2 }) → Top-2 日记
  │
  ├─ Step3: 格式化日记内容为上下文字符串
  │
  ├─ Step4: 拼装 prompt（角色设定 + 日记上下文 + 问题）
  │
  └─ Step5: model.invoke(prompt) → AI 温暖回答
```

---

## 九、概念速查

| 概念 | 说明 |
|------|------|
| **Collection** | 向量集合，类比 SQL 的表 |
| **FloatVector** | 向量字段类型，必须指定维度 dim |
| **IVF_FLAT** | 一种向量索引算法，精度高，中等数据量推荐 |
 | **COSINE** | 余弦相似度，文本语义搜索首选度量方式 |
| **loadCollection** | 把集合加载到内存，search 前必须执行 |
| **upsert** | 主键存在则更新，不存在则插入 |
| **filter 表达式** | Milvus 的字段过滤语法，用于 delete/query |
| **output_fields** | search 时指定返回哪些字段 |
| **19530** | Milvus gRPC 端口，Node.js SDK 连接地址 |
| **Attu** | Milvus 官方 GUI 工具，可视化管理集合和数据 |

---

## 十、与 rag-test 的学习路径衔接

```
rag-test（RAG 原理学习）
  └── MemoryVectorStore → 零配置，理解 RAG 核心原理
  └── Loader + Splitter → 从真实来源加载和分割文档

milvus-test（持久化向量数据库）
  └── Milvus 本地部署 → Docker + docker-compose
  └── CRUD 操作 → insert / search / upsert / delete
  └── Milvus + RAG → 替换 MemoryVectorStore，数据持久化


下一步学习方向：
  ① 持久化 RAG：用 Milvus 替代 MemoryVectorStore，知识库一次写入多次使用
  ② 高级过滤检索：search 时同时加 filter（如只搜 mood="happy" 的日记）
  ③ 大规模数据：真实 PDF/网页文档 → Loader → Splitter → Milvus
  ④ Agent + Milvus：把 Milvus 检索封装成 Tool，供 Agent 自动调用
```
