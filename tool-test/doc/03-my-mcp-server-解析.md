# MCP 学习笔记：从写 Server 到使用生态

> 本文档记录了 MCP（Model Context Protocol）的完整学习路径，涵盖概念理解、自己写 Server、LangChain 代码接入、使用公共 MCP 生态四个阶段。
>
> 涉及源文件：`src/my-mcp-server.mjs` · `src/langchain-mcp-test.mjs` · `src/mcp-test.mjs`

## 学习路径总览

```
阶段一：理解 MCP 是什么，解决什么问题
  ↓
阶段二：自己写第一个 MCP Server，接入 Cursor（my-mcp-server.mjs）
  ↓
阶段三：在 LangChain Agent 里用代码接入 MCP Server（langchain-mcp-test.mjs）
  ↓
阶段四：使用现成的公共 MCP Server 完成复杂任务（mcp-test.mjs）
```

---

## 阶段一：MCP 是什么，解决什么问题

### 背景：工具碎片化问题

在 MCP 出现之前，每个 AI 产品都要自己实现工具调用逻辑，没有统一标准：

```
MCP 之前：
  Cursor      ─── 自己的插件方式 ───> 工具A
  Claude      ─── 另一套扩展方式 ──> 工具A  （同一个工具需要适配多次）
  自己的Agent ─── 手动硬编码 ──────> 工具A

MCP 之后：
  Cursor      ─┐
  Claude      ─┤── MCP 标准协议 ──> 工具A  （只需实现一次）
  自己的Agent ─┘
```

**MCP（Model Context Protocol）** 是 Anthropic 提出的开放协议，核心目标是：

> **让 AI 模型以标准化的方式连接外部工具和数据源。**

类比：USB 统一了设备接口，HTTP 统一了 Web 通信，MCP 统一了"AI 调用工具"的方式。

---

### 三个核心角色

| 角色 | 类比 | 职责 |
|------|------|------|
| **MCP Client** | USB 接口（电脑） | 发现工具、决策调用、解析结果（Cursor、LangChain Agent…） |
| **MCP Server** | USB 设备（U盘、键盘） | 提供工具能力，等待被调用 |
| **Transport** | USB 数据线 | 负责 Client 和 Server 之间的消息传输 |

---

### 两种传输方式

| 方式 | 场景 | 配置 | 特点 |
|------|------|------|------|
| **stdio**（标准输入/输出） | Server 运行在本机 | `command` + `args` 启动子进程 | 零网络依赖，安全，进程间管道通信 |
| **HTTP / SSE** | Server 部署在远程服务器 | `url` 指向远端地址 | 适合跨机器调用，比如第三方提供的 MCP 服务 |

通信协议底层统一使用 **JSON-RPC 2.0**，无论哪种传输方式，消息格式都一样。

---

### 三种能力

MCP Server 可以向 Client 提供三类能力：

| 能力类型 | 特点 | 典型用途 |
|---------|------|---------|
| **Tool** | 有入参，AI 主动调用，执行某件事 | 查数据库、搜地点、写文件、控制浏览器 |
| **Resource** | 可读取的数据，不接收入参 | 使用文档、配置信息、上下文数据 |
| **Prompt** | 预定义的对话模板，带参数占位符 | 标准化的任务提示词 |

**AI 何时调用 Tool？**
1. 用户的意图与某个 Tool 的 `description` 语义匹配
2. AI 根据 `inputSchema` 提取出参数值
3. AI 发出调用请求，等待结果，再基于结果继续回答

---

## 阶段二：自己写第一个 MCP Server，接入 Cursor

> 源文件：`src/my-mcp-server.mjs`

### 2.1 与"内嵌 Tool"的区别

之前学的 Tool（`all-tools.mjs`）是把工具和 Agent 代码写在一起的。MCP Server 是把工具**独立成一个进程**：

| 对比点 | 内嵌 Tool（`all-tools.mjs`） | MCP Server（`my-mcp-server.mjs`） |
|--------|----------------------------|----------------------------------|
| 工具定义位置 | 和 Agent 代码写在一起 | **独立进程**，与调用方解耦 |
| 调用方 | 只有自己写的 Agent | **任何 MCP Client**（Cursor、Claude、LangChain…） |
| 通信方式 | 函数直接调用 | **JSON-RPC 标准协议** |
| 复用性 | 只能自己用 | 写一次，到处接入 |

### 2.2 这个 Server 提供了什么

- **Tool**：`query_user`，接收用户 ID，从内存数据库查询并返回用户信息
- **Resource**：`使用指南`（URI：`docs://guide`），提供可读取的说明文档

### 2.3 Server 代码逐段解析

#### ① 依赖导入

```js
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import { z } from 'zod';
```

| 导入 | 作用 |
|------|------|
| `McpServer` | MCP 官方 SDK 的服务端核心类，管理工具和资源的注册 |
| `StdioServerTransport` | stdio 传输层实现，让 Server 通过标准输入/输出收发消息 |
| `z`（zod） | 定义工具入参的类型和校验规则，同时生成供 AI 阅读的 Schema |

#### ② 注册 Tool：`registerTool`

```js
server.registerTool('query_user', {
  description: '查询数据库中的用户信息。输入用户 ID，返回该用户的详细信息（姓名、邮箱、角色）。',
  inputSchema: {
    userId: z.string().describe('用户 ID，例如: 001, 002, 003'),
  },
}, async ({ userId }) => {
  const user = database.users[userId];
  return {
    content: [{ type: 'text', text: `用户信息：...` }],
  };
});
```

`registerTool` 接收三个参数：

- **工具名**：AI 通过这个名字识别和调用工具，命名规范：小写 + 下划线
- **描述对象**：`description` 是给 AI 看的说明（决定 AI 何时调用），`inputSchema` 用 Zod 定义入参结构
- **处理函数**：执行业务逻辑，返回值必须是 `{ content: [{ type: 'text', text: '...' }] }` 格式

#### ③ 注册 Resource：`registerResource`

```js
server.registerResource('使用指南', 'docs://guide', {
  description: 'MCP Server 使用文档',
  mimeType: 'text/plain',
}, async () => {
  return {
    contents: [{ uri: 'docs://guide', mimeType: 'text/plain', text: `...` }],
  };
});
```

Resource 与 Tool 的区别：Resource 是**被读取**的静态/动态数据，不接收入参；Tool 是**被调用**的操作，有明确的入参和执行逻辑。

#### ④ 建立传输连接

```js
const transport = new StdioServerTransport();
await server.connect(transport);
```

`connect` 完成握手后，Server 进入**持续运行状态**，监听来自 Client 的请求，不会退出。

---

### 2.4 接入 Cursor：`mcp.json` 配置

```json
{
  "mcpServers": {
    "my-mcp-server": {
      "transport": "stdio",
      "command": "node",
      "args": ["/Users/dxy1/Documents/AI/Agent 开发学习/tool-test/src/my-mcp-server.mjs"],
      "env": {}
    }
  }
}
```

| 字段 | 含义 |
|------|------|
| `transport` | 传输方式，`"stdio"` 表示启动本地子进程 |
| `command` | 启动命令 |
| `args` | 参数，即脚本文件路径 |
| `env` | 注入的环境变量，可传 API Key 等 |

> - `~/.cursor/mcp.json`：全局配置，对所有项目生效
> - `.cursor/mcp.json`（项目根目录）：项目级配置，只对当前项目生效

---

### 2.5 完整调用链路（Cursor 版）

以"帮我查一下用户 001 的信息"为例：

```
Cursor 启动时
  └── 读取 mcp.json → 执行 node my-mcp-server.mjs（启动子进程）
  └── 通过 stdio 握手，发送 tools/list
  └── 得知：有 query_user 工具，需要参数 userId

用户发消息："帮我查一下用户 001 的信息"
  └── AI 分析意图，决定调用 query_user，提取 userId = "001"

Cursor 发送 JSON-RPC 请求（通过 stdin）：
  {
    "jsonrpc": "2.0",
    "method": "tools/call",
    "params": { "name": "query_user", "arguments": { "userId": "001" } }
  }

Server 处理：
  └── 执行 database.users["001"] → 找到张三
  └── 组装返回结果，通过 stdout 写回响应

AI 整合结果：
  └── 结合工具返回内容，组织最终回答
  └── "用户001是张三，邮箱 zhangsan@example.com，角色管理员"
```

---

## 阶段三：在 LangChain Agent 里接入 MCP Server

> 源文件：`src/langchain-mcp-test.mjs`

同一个 `my-mcp-server.mjs` 不改一行代码，直接被 LangChain Agent 接入使用——这正是 MCP 协议化的价值。

### 3.1 与 Cursor 接入方式对比

| 对比点 | Cursor（`mcp.json`） | LangChain（`MultiServerMCPClient`） |
|--------|---------------------|-------------------------------------|
| **配置位置** | `~/.cursor/mcp.json` 配置文件 | 代码中直接声明 `mcpServers` 对象 |
| **Server 启动** | Cursor 启动时自动拉起，后台常驻 | 调用 `getTools()` 时自动启动子进程 |
| **工具发现** | Cursor AI 自动获取并注入上下文 | 代码手动调用 `getTools()` 返回工具数组 |
| **工具绑定** | AI 框架内部处理 | 显式调用 `model.bindTools(tools)` |
| **Resource 读取** | AI 可主动订阅/请求 | 代码手动 `listResources()` + `readResource()` |
| **Agent 循环** | Cursor 内置，对用户透明 | 代码自己实现，可完全自定义 |
| **进程清理** | Cursor 关闭时自动回收 | 需显式调用 `mcpClient.close()` |

### 3.2 `MultiServerMCPClient` 配置

```js
const mcpClient = new MultiServerMCPClient({
    mcpServers: {
        'my-mcp-server': {
            command: "node",
            args: ["/Users/.../my-mcp-server.mjs"]
        }
    }
});
```

`mcpServers` 的结构与 `mcp.json` 完全对应。`MultiServerMCPClient` 支持同时配置多个 Server，工具名自动加上 Server 前缀避免冲突。

**关键方法：**

| 方法 | 作用 |
|------|------|
| `getTools()` | 启动 Server 子进程，发送 `tools/list`，返回 LangChain 格式工具数组 |
| `listResources()` | 返回各 Server 的 Resource 元数据列表 |
| `readResource(serverName, uri)` | 读取指定 Resource 的实际内容 |
| `close()` | 关闭所有子进程，释放资源 |

### 3.3 代码逐段解析

#### ① 初始化：模型和 MCP 客户端分开创建

```js
const model = new ChatOpenAI({ modelName: "qwen-plus", ... });
const mcpClient = new MultiServerMCPClient({ mcpServers: { ... } });
```

此时两者都还未真正工作：`model` 不知道有哪些工具，`mcpClient` 还没启动子进程。

#### ② 获取工具并绑定到模型

```js
const tools = await mcpClient.getTools();       // 触发子进程启动，拿回工具列表
const modelWithTools = model.bindTools(tools);  // 把工具描述注入 LLM 的系统提示
```

`bindTools` 让模型在每次 `invoke` 时都知道"我可以调用哪些工具、参数格式是什么"。

#### ③ 读取 Resource，注入 SystemMessage

```js
const res = await mcpClient.listResources();
let resourceContent = '';
for (const [serverName, resources] of Object.entries(res)) {
    for (const resource of resources) {
        const content = await mcpClient.readResource(serverName, resource.uri);
        resourceContent += content[0].text;
    }
}
```

Cursor 的 AI 可以主动订阅 Resource，LangChain 需要手动读取后塞进 `SystemMessage`，相当于让 AI 每次对话前先读一遍说明书。

#### ④ Agent 循环（ReAct 模式）

```
invoke → 有 tool_calls？
    是 → 逐个执行工具 → 把结果作为 ToolMessage 追加到 messages → 再次 invoke
    否 → 返回最终答案，退出循环
```

| 消息类型 | 作用 |
|----------|------|
| `SystemMessage` | 系统提示，包含 Resource 内容 |
| `HumanMessage` | 用户问题 |
| `AIMessage` | AI 回复，可能包含 `tool_calls` 字段 |
| `ToolMessage` | 工具执行结果，必须带 `tool_call_id` 与 AI 请求匹配 |

`maxIterations` 是安全上限，防止出错时陷入死循环。

#### ⑤ 关闭连接

```js
await mcpClient.close();
```

必须显式调用，否则子进程持续占用资源，Node.js 进程也不会正常退出。

### 3.4 完整调用链路（LangChain 版）

```
getTools()
  └── 启动 my-mcp-server.mjs 子进程
  └── 发送 tools/list → 收到 query_user 工具描述
model.bindTools(tools) → 工具描述注入模型系统提示

runAgentWithTools("查一下用户 002 的信息")
  └── 第 1 轮 invoke
       └── AI 决定调用 query_user，返回：
           tool_calls: [{ name: "query_user", args: { userId: "002" }, id: "call_xxx" }]
  └── 执行工具：foundTool.invoke({ userId: "002" })
       └── 通过 MCP 协议（JSON-RPC over stdio）发送 tools/call 请求
       └── Server 查询 → 返回 "李四" 的信息
  └── 追加 ToolMessage({ content: "...", tool_call_id: "call_xxx" })
  └── 第 2 轮 invoke → AI 看到工具结果，无新 tool_calls，返回最终回复

mcpClient.close() → 关闭子进程
```

---

## 阶段四：使用现成的公共 MCP Server 完成复杂任务

> 源文件：`src/mcp-test.mjs`

### 4.1 核心认知：不需要什么都自己写

MCP 生态中已有大量现成的 Server，直接接入即可。

**关键点**：不需要知道高德 API 怎么用、Chrome DevTools 协议怎么调——只需要接入对应的 MCP Server，AI 会自己读取每个 Tool 的 `description` 和 `inputSchema`，自动判断何时调用、传入什么参数。开发者完全不用关心底层 API 细节。

### 4.2 本次使用的三个公共 MCP Server

| Server | 传输方式 | 启动方式 | 提供的能力 |
|--------|---------|---------|-----------|
| `amap-maps-streamableHTTP` | **HTTP（远程）** | 直接连 URL | 地点搜索、路线规划、获取 POI 图片等 |
| `@modelcontextprotocol/server-filesystem` | **stdio（本地）** | `npx -y` 启动 | 读写文件、创建目录、列出文件 |
| `chrome-devtools-mcp` | **stdio（本地）** | `npx -y` 启动 | 打开 Tab、操作 DOM、执行 JS、修改页面内容 |

### 4.3 多 Server 配置解析

```js
const mcpClient = new MultiServerMCPClient({
    mcpServers: {
        // 自己写的 Server：stdio 本地进程
        'my-mcp-server': {
            command: "node",
            args: ["/Users/.../my-mcp-server.mjs"]
        },
        // 高德地图：HTTP 远程，直接用 url 字段
        "amap-maps-streamableHTTP": {
            "url": "https://mcp.amap.com/mcp?key=" + process.env.AMAP_MAPS_API_KEY
        },
        // FileSystem：stdio，用 npx 启动官方包，args 末尾追加允许访问的目录
        "filesystem": {
            "command": "npx",
            "args": [
                "-y",
                "@modelcontextprotocol/server-filesystem",
                ...(process.env.ALLOWED_PATHS.split(','))
            ]
        },
        // Chrome DevTools：stdio，用 npx 启动
        "chrome-devtools": {
            "command": "npx",
            "args": ["-y", "chrome-devtools-mcp@latest"]
        },
    }
});
```

**两种传输方式的配置差异：**

| 传输方式 | 字段 | 说明 |
|---------|------|------|
| stdio（本地） | `command` + `args` | `MultiServerMCPClient` 负责启动子进程，进程间管道通信 |
| HTTP（远程） | `url` | 直接连接远端 Server，无需本地启动进程 |

使用 `npx -y` 启动的好处：不需要提前 `npm install`，`npx` 会自动下载并运行最新版本的包。

### 4.4 工具返回值格式差异的处理

不同 MCP Server 实现规范不完全统一，返回格式可能不同，需要做兼容处理：

```js
let contentStr;
if (typeof toolResult === 'string') {
    // 自己写的 Server：直接返回字符串
    contentStr = toolResult;
} else if (toolResult && toolResult.text) {
    // FileSystem MCP 等：返回 { text: "..." } 对象
    contentStr = toolResult.text;
}
```

这是使用第三方 MCP Server 时需要注意的实际问题：官方 SDK 封装的 Server 和社区 Server 的返回格式可能存在差异。

### 4.5 实战：AI 协同多工具完成复杂任务

`mcp-test.mjs` 中演示了三个递进难度的任务，展示 AI 如何自主串联多个工具：

**任务一：单工具查询**
```
"北京南站附近的5个酒店，以及去的路线"
  └── AI 调用 amap-maps-streamableHTTP 的地点搜索工具
  └── AI 调用 amap-maps-streamableHTTP 的路线规划工具
  └── 汇总结果回复用户
```

**任务二：跨工具，结果写入文件**
```
"北京南站附近的5个酒店，以及去的路线，路线规划生成文档保存到 .../Test 的一个 md 文件"
  └── AI 调用高德地图工具 → 获取酒店和路线信息
  └── AI 调用 filesystem 的 write_file 工具 → 把内容写入 md 文件
  └── 无需告诉 AI 具体怎么写文件，AI 读了 filesystem 工具的 description 就知道了
```

**任务三：多步跨工具协作，控制浏览器**
```
"北京南站附近的酒店，最近的 3 个，拿到酒店图片，打开浏览器展示每个酒店图片，
 每个 tab 一个 url，并把页面标题改为酒店名"

AI 自主规划并串联执行：
  1. 调用高德地图 → 搜索附近酒店，获取最近 3 个
  2. 调用高德地图 → 获取每个酒店的图片 URL
  3. 调用 chrome-devtools → 打开第 1 个 Tab，导航到图片 URL
  4. 调用 chrome-devtools → 用 JS 把页面 <title> 改为酒店名
  5. 重复步骤 3-4，处理第 2、3 个酒店（每个 Tab 一个）
```

这个例子的关键：**AI 自己读了各 MCP Server 的工具描述后，自主规划了多步骤的执行顺序**，开发者只需要一句自然语言描述任务目标。

---

## 总结：MCP 核心概念速查

| 概念 | 类比 | 说明 |
|------|------|------|
| **MCP 协议** | USB 接口标准 | 定义 Client 和 Server 如何沟通的标准 |
| **MCP Server** | USB 设备（U盘、键盘） | 提供工具能力的独立进程 |
| **MCP Client** | USB 接口（电脑） | 发现和使用工具的一方（Cursor、LangChain…） |
| **Transport** | USB 数据线 | stdio（本地管道）或 HTTP（远程连接） |
| **Tool** | 设备的功能按钮 | 有入参，被 AI 主动调用执行操作 |
| **Resource** | 设备中存的文件 | 可被读取的数据，无入参 |
| **mcp.json** | 设备驱动安装 | 告诉 Cursor 去哪找、怎么启动 Server |

### 两种 Client 的使用场景

| | Cursor | LangChain Agent |
|-|--------|-----------------|
| **适合场景** | 日常开发辅助、交互式对话 | 构建自动化 Agent、集成到业务代码 |
| **控制粒度** | 低（AI 自主决策） | 高（代码完全掌控循环逻辑） |
| **上手成本** | 低（配置 json 即可） | 中（需要写 Agent 循环代码） |
| **可定制性** | 低 | 高（可加日志、重试、多步规划等） |

### MCP 生态的意义

```
你写一个 MCP Server（my-mcp-server.mjs）
      │
      ├──> Cursor 可以用         （mcp.json 配置）
      ├──> Claude Desktop 可以用  （同样 mcp.json 配置）
      ├──> LangChain Agent 可以用 （MultiServerMCPClient 代码接入）
      └──> 其他任何 MCP Client    （只需写一次，到处运行）

你接入一个公共 MCP Server（高德、FileSystem、Chrome DevTools…）
      │
      └──> AI 读取工具描述，自动知道如何调用
           无需了解底层 API，无需自己写 Tool
           一句自然语言，AI 自主串联多工具完成复杂任务
```

工具能力只需实现（或接入）一次，通过 MCP 标准协议，任何支持 MCP 的客户端都能无缝使用。这正是 MCP 协议的核心价值所在。
