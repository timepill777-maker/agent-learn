# LangChain Tool 学习文档：tool-file-read 案例解析

> 本文档基于 `src/tool-file-read.mjs` 案例，系统梳理从零实现第一个 LangChain Tool 所涉及的核心知识点。

---

## 一、案例概述与目标

### 这个案例做了什么？

构建了一个"代码助手"Agent，它能够：

1. 接收用户的自然语言指令（"请读取某文件并解释"）
2. 自主决定调用 `read_file` 工具去读取文件
3. 拿到文件内容后，再结合内容进行分析和解释
4. 将最终解释返回给用户

### 与 `hello-langchain.mjs` 的区别

| 特性 | hello-langchain.mjs | tool-file-read.mjs |
|------|--------------------|--------------------|
| 功能 | 基础对话 | 带工具调用的 Agent |
| 与外部交互 | 无 | 可读取文件系统 |
| 消息类型 | 单次调用 | 多轮对话 + ToolMessage |
| 核心模式 | Chatbot | ReAct 循环雏形 |

---

## 二、项目依赖说明

```json
{
  "@langchain/core": "^1.1.29",
  "@langchain/openai": "^1.2.11",
  "zod": "^4.3.6",
  "dotenv": "^17.3.1"
}
```

| 依赖包 | 作用 |
|--------|------|
| `@langchain/openai` | 封装 OpenAI 兼容接口，提供 `ChatOpenAI` 类 |
| `@langchain/core` | LangChain 核心层，提供 `tool()`、各类 Message、`ToolMessage` 等 |
| `zod` | TypeScript 优先的 Schema 校验库，用于定义工具的入参结构 |
| `dotenv` | 从 `.env` 文件加载环境变量（API Key、BaseURL 等） |

---

## 三、知识点一：ChatOpenAI 模型初始化

```js
const model = new ChatOpenAI({
  modelName: process.env.MODEL_NAME || "qwen-coder-turbo",
  apiKey: process.env.OPENAI_API_KEY,
  temperature: 0,
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL,
  },
});
```

### 参数解析

| 参数 | 含义 |
|------|------|
| `modelName` | 使用的模型名称，支持 OpenAI 兼容格式的任意模型（如 qwen、deepseek 等） |
| `apiKey` | 接口鉴权 Key，从环境变量读取保证安全 |
| `temperature` | 生成随机性，`0` 表示最确定/最稳定的输出，适合工具调用场景 |
| `configuration.baseURL` | 自定义 API 地址，支持国内或第三方 OpenAI 兼容代理 |

> **为什么 temperature 设为 0？**  
> 工具调用要求模型输出严格符合 JSON Schema 格式的参数，temperature=0 减少随机性，使工具调用更稳定可靠。

---

## 四、知识点二：用 Zod 定义输入 Schema

```js
import { z } from 'zod';

schema: z.object({
  filePath: z.string().describe('要读取的文件路径'),
})
```

### Zod 是什么？

Zod 是一个 **运行时类型校验库**，可以定义数据的结构和类型。在 LangChain 工具中，它的作用是：

1. **告知大模型**：工具需要什么参数（类型、含义）
2. **校验入参**：确保大模型传来的参数符合预期格式
3. **自动生成 JSON Schema**：LangChain 内部将 Zod Schema 转成 JSON Schema 格式传给模型

### 常用 Zod 类型

```js
z.string()           // 字符串
z.number()           // 数字
z.boolean()          // 布尔值
z.array(z.string())  // 字符串数组
z.object({ ... })    // 对象
z.enum(['a', 'b'])   // 枚举

// 链式方法
z.string().describe('描述')   // 添加字段描述（会传给模型）
z.string().optional()         // 可选字段
z.number().min(0).max(100)    // 数值范围
```

---

## 五、知识点三：使用 `tool()` 创建工具

```js
import { tool } from '@langchain/core/tools';

const readFileTool = tool(
  async ({ filePath }) => {
    const content = await fs.readFile(filePath, 'utf-8');
    return `文件内容:\n${content}`;
  },
  {
    name: 'read_file',
    description: '用此工具来读取文件内容。当用户要求读取文件、查看代码、分析文件内容时，调用此工具。输入文件路径（可以是相对路径或绝对路径）。',
    schema: z.object({
      filePath: z.string().describe('要读取的文件路径'),
    }),
  }
);
```

### `tool()` 函数的两个参数

**第一个参数：工具函数（执行逻辑）**
- 接收大模型传来的参数对象（已经过 Zod 校验）
- 执行实际操作（读文件、查数据库、调 API 等）
- 返回字符串结果（最终会变成 `ToolMessage` 的内容）

**第二个参数：工具配置（元数据）**

| 字段 | 作用 |
|------|------|
| `name` | 工具的唯一标识，大模型会用这个名字来"点名"调用 |
| `description` | **最重要的字段**：描述工具的用途和使用时机，大模型依据此决定是否调用 |
| `schema` | 入参结构定义，大模型据此填写正确的参数 |

> **description 的写法直接影响工具调用效果！**  
> 好的 description 应该包含：何时使用、能做什么、入参期望。

---

## 六、知识点四：`bindTools` — 让大模型感知工具

```js
const tools = [readFileTool];

const modelWithTools = model.bindTools(tools);
```

### 发生了什么？

`bindTools` 将工具信息（name、description、JSON Schema）序列化后，在每次调用时作为 `tools` 字段附加到请求体中，发送给模型：

```json
{
  "model": "qwen-coder-turbo",
  "messages": [...],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "read_file",
        "description": "...",
        "parameters": {
          "type": "object",
          "properties": {
            "filePath": { "type": "string", "description": "要读取的文件路径" }
          },
          "required": ["filePath"]
        }
      }
    }
  ]
}
```

模型看到 `tools` 后，就知道"我可以调用这些工具"，从而在合适时机输出工具调用指令，而不是直接回答。

---

## 七、知识点五：消息类型体系

LangChain 将对话抽象为不同角色的消息，完整的消息历史就是"工作记忆"。

```js
import { HumanMessage, SystemMessage, ToolMessage } from '@langchain/core/messages';
```

### 四种核心消息

```
SystemMessage   ──  定义 AI 的角色、行为规则（整个会话只在开头设一次）
HumanMessage    ──  用户的输入
AIMessage       ──  模型的回复（即 response 对象，可能含 tool_calls）
ToolMessage     ──  工具的执行结果（专门对应一次工具调用）
```

### 消息在对话中的演变

```
[0] SystemMessage  { content: "你是代码助手..." }
[1] HumanMessage   { content: "请读取文件 X 并解释" }
[2] AIMessage      { content: "", tool_calls: [{ name: "read_file", args: { filePath: "X" } }] }
[3] ToolMessage    { content: "文件内容: ...", tool_call_id: "call_abc123" }
[4] AIMessage      { content: "这段代码实现了..." }
```

### ToolMessage 的 `tool_call_id` 为什么重要？

当模型同时发出多个工具调用时，需要通过 `tool_call_id` 将每个工具结果与对应的调用精确匹配，避免混淆。

```js
new ToolMessage({
  content: toolResults[index],    // 工具执行的返回值
  tool_call_id: toolCall.id,      // 对应的工具调用 ID，由模型生成
})
```

---

## 八、知识点六：Tool Call 执行循环（核心流程）

这是整个案例最核心的部分，实现了一个简单的 **ReAct 执行循环**：

```js
// 第一次调用
let response = await modelWithTools.invoke(messages);
messages.push(response); // 将 AIMessage 加入历史

// 循环：只要模型还想调用工具，就继续执行
while (response.tool_calls && response.tool_calls.length > 0) {
  
  // 步骤 1：并发执行所有工具调用
  const toolResults = await Promise.all(
    response.tool_calls.map(async (toolCall) => {
      const tool = tools.find(t => t.name === toolCall.name); // 按名字找到工具
      const result = await tool.invoke(toolCall.args);         // 执行工具
      return result;
    })
  );

  // 步骤 2：将所有工具结果追加到消息历史
  response.tool_calls.forEach((toolCall, index) => {
    messages.push(new ToolMessage({
      content: toolResults[index],
      tool_call_id: toolCall.id,
    }));
  });

  // 步骤 3：携带完整历史再次调用模型
  response = await modelWithTools.invoke(messages);
  messages.push(response);
}

// 循环结束：模型不再调用工具，输出最终文本回复
console.log(response.content);
```

### 循环的退出条件

`response.tool_calls` 为空或不存在时退出，此时 `response.content` 就是最终的文字回复。

### 为什么用 `Promise.all`？

模型可能在一次响应中要求调用多个工具（例如同时读取多个文件），`Promise.all` 并发执行所有工具，而不是串行等待，提升效率。

---

## 九、完整执行流程图

```mermaid
sequenceDiagram
    participant User as 用户
    participant App as 应用程序
    participant LLM as 大模型(with tools)
    participant Tool as read_file工具

    User->>App: "请读取 src/tool-file-read.mjs 并解释"
    App->>LLM: invoke([SystemMsg, HumanMsg])
    LLM-->>App: AIMessage { tool_calls: [read_file("src/tool-file-read.mjs")] }
    
    Note over App: 检测到 tool_calls，进入循环
    
    App->>Tool: tool.invoke({ filePath: "src/tool-file-read.mjs" })
    Tool-->>App: "文件内容: import 'dotenv/config'..."
    
    App->>LLM: invoke([SystemMsg, HumanMsg, AIMsg, ToolMsg])
    LLM-->>App: AIMessage { content: "这段代码实现了...", tool_calls: [] }
    
    Note over App: tool_calls 为空，退出循环
    
    App->>User: 输出最终解释
```

---

## 十、关键代码逐行注解

```js
// ① 导入环境变量（必须放在最顶部）
import 'dotenv/config';

// ② 导入 LangChain 核心模块
import { ChatOpenAI } from '@langchain/openai';          // OpenAI 兼容模型
import { tool } from '@langchain/core/tools';             // 工具创建函数
import { HumanMessage, SystemMessage, ToolMessage }       // 消息类型
  from '@langchain/core/messages';
import fs from 'node:fs/promises';                        // Node.js 文件系统（异步版）
import { z } from 'zod';                                  // Schema 校验库

// ③ 初始化模型（temperature=0 提高工具调用稳定性）
const model = new ChatOpenAI({ ... });

// ④ 定义工具：函数 + 元数据
const readFileTool = tool(
  async ({ filePath }) => { ... },  // 工具执行逻辑
  { name, description, schema }     // 工具元数据（传给模型）
);

// ⑤ 将工具绑定到模型（后续调用时自动携带工具描述）
const modelWithTools = model.bindTools([readFileTool]);

// ⑥ 构建初始消息历史
const messages = [new SystemMessage(...), new HumanMessage(...)];

// ⑦ 第一次推理：模型决定是否需要调用工具
let response = await modelWithTools.invoke(messages);
messages.push(response);  // ← 必须把 AIMessage 存入历史！

// ⑧ Tool Call 执行循环
while (response.tool_calls && response.tool_calls.length > 0) {
  
  // 并发执行所有工具
  const toolResults = await Promise.all(
    response.tool_calls.map(async (toolCall) => {
      const tool = tools.find(t => t.name === toolCall.name); // 按名查工具
      return await tool.invoke(toolCall.args);                 // 执行并返回结果
    })
  );

  // 将工具结果封装为 ToolMessage，追加到历史
  response.tool_calls.forEach((toolCall, index) => {
    messages.push(new ToolMessage({
      content: toolResults[index],
      tool_call_id: toolCall.id,   // 关键：与 AIMessage 中的调用 ID 对应
    }));
  });

  // 携带完整上下文再次推理
  response = await modelWithTools.invoke(messages);
  messages.push(response);
}

// ⑨ 输出最终纯文本回复
console.log(response.content);
```

---

## 十一、常见疑问 Q&A

**Q1：为什么要把 `response`（AIMessage）push 进 messages？**

大模型是无状态的，每次 `invoke` 都需要传入完整的对话历史。如果不把 AIMessage 存入 messages，下次调用时模型就不知道自己之前做了什么决定，无法形成连贯的多轮对话。

---

**Q2：大模型如何"决定"什么时候调用工具？**

模型根据以下信息综合判断：
- `SystemMessage` 中的工作流程说明
- 工具的 `description`（何时应该调用）
- 用户的 `HumanMessage` 内容

如果用户说"读取文件"，且工具 description 包含"当用户要求读取文件时"，模型就会倾向于调用该工具。

---

**Q3：工具是在本地执行还是在服务器执行？**

工具**完全在本地执行**。大模型只负责决策"要调用哪个工具、传什么参数"，实际执行由本地代码完成。这是 Tool Call 的关键设计：能力扩展不受模型限制。

---

**Q4：如果模型传来错误的工具名或参数怎么办？**

代码中已有防御处理：
```js
const tool = tools.find(t => t.name === toolCall.name);
if (!tool) {
  return `错误: 找不到工具 ${toolCall.name}`;
}
try {
  const result = await tool.invoke(toolCall.args);
  return result;
} catch (error) {
  return `错误: ${error.message}`;
}
```
错误信息会作为 ToolMessage 的 content 返回给模型，模型可以据此调整策略。

---

**Q5：`model.bindTools()` 和直接在 invoke 时传 tools 有什么区别？**

效果相同，`bindTools` 是提前绑定的便捷方式，适合固定工具集的场景。在需要动态工具列表时，也可以在每次 `invoke` 时通过 `{ tools: [...] }` 选项传入。

---

## 十二、学习延伸建议

基于本案例，可以按以下路径继续深入：

### 下一步实践

1. **添加更多工具**：写入文件、列出目录、执行命令 — 体验多工具协作
2. **并行工具调用**：让模型同时读取多个文件，观察 `Promise.all` 的效果
3. **错误恢复**：工具执行失败时，模型能否自动重试或换策略

### 进阶概念

| 概念 | 描述 |
|------|------|
| **ReAct 模式** | Reasoning + Acting 循环，本案例是其最简实现 |
| **LangGraph** | LangChain 的图结构工作流框架，适合复杂多步 Agent |
| **Agent 框架** | `createReactAgent()` 等封装好的 Agent，简化循环代码 |
| **Streaming** | 流式输出工具调用过程，提升用户体验 |
| **记忆（Memory）** | 将消息历史持久化，支持跨会话记忆 |

### 推荐阅读顺序

```
hello-langchain.mjs          ← 已完成：基础模型调用
tool-file-read.mjs           ← 当前：Tool 定义与 ReAct 循环
↓
添加更多工具（write、list 等） ← 下一步：多工具 Agent
↓
使用 LangGraph 重构           ← 进阶：图结构工作流
↓
集成向量数据库（RAG）          ← 高级：检索增强生成
```

---

*文档生成时间：2026-03-04 | 对应源文件：`src/tool-file-read.mjs`*
