# LangChain Agent 学习文档：mini-cursor 案例解析

> 本文档基于 `src/node-exec.mjs`、`src/all-tools.mjs`、`src/mini-cursor.mjs` 三个文件，系统梳理从"单一工具 Agent"到"多工具自主 Agent"的演进，以及底层 Node.js `child_process` 模块的核心用法。

---

## 一、案例概述

### 这个案例做了什么？

构建了一个名为 **mini-cursor** 的多工具 Agent，它能够：

1. 接收一段自然语言任务描述（"创建一个 React TodoList 项目"）
2. 自主决策调用顺序：先创建项目 → 修改源码 → 安装依赖 → 启动服务器
3. 通过 4 个工具与操作系统文件系统和 Shell 交互
4. 形成 **ReAct 循环**，持续推理直到任务完成

### 与上一案例的对比演进

| 维度 | tool-file-read.mjs | mini-cursor.mjs |
|------|-------------------|-----------------|
| 工具数量 | 1 个（read_file） | 4 个（读/写/执行/列目录） |
| Agent 能力 | 读取 + 解释 | 创建项目、修改代码、执行命令 |
| 操作复杂度 | 单次工具调用 | 多轮工具调用链 |
| Prompt 工程 | 简单指令 | 详细规则约束 AI 行为 |
| Node.js 依赖 | 仅 `fs` | `fs` + `child_process` |

---

## 二、阶段一：认识 child_process 模块（node-exec.mjs）

在实现"执行命令工具"之前，先通过 `node-exec.mjs` 独立实验了 Node.js 内置的 `child_process` 模块。

### 2.1 spawn 的基本用法

```js
import { spawn } from 'node:child_process';

const child = spawn(cmd, args, {
  cwd,           // 工作目录
  stdio: 'inherit', // 标准输入输出继承父进程
  shell: true,   // 通过 shell 执行
});
```

**三个参数的含义：**

| 参数 | 含义 |
|------|------|
| `cmd` | 要执行的命令，如 `'echo'`、`'pnpm'` |
| `args` | 参数数组，如 `['-e', '"hello"']` |
| `options` | 配置对象，包含 cwd、stdio、shell 等 |

### 2.2 spawn vs exec — 如何选择？

| 对比项 | `spawn` | `exec` |
|--------|---------|--------|
| 输出方式 | 流式（Stream），边执行边输出 | 缓冲（Buffer），执行完毕后一次性返回 |
| 适合场景 | 长时间运行的命令（如 `pnpm install`、`dev server`） | 简短命令，需要获取完整输出字符串 |
| 内存 | 不积累输出，安全 | 输出过大会超出 `maxBuffer` 限制 |
| 实时显示 | 天然支持（配合 `stdio: 'inherit'`） | 不支持实时显示 |

> **结论**：Agent 执行任意用户命令时，`spawn` 是首选，因为不知道命令运行多久，也不知道输出有多大。

### 2.3 stdio 配置详解

`stdio` 控制子进程的标准流（stdin/stdout/stderr）如何与父进程连接：

| stdio 值 | 效果 |
|----------|------|
| `'inherit'` | 子进程直接使用父进程的终端，**输出实时可见** |
| `'pipe'` | 创建管道，可通过 `child.stdout.on('data', ...)` 捕获输出到字符串 |
| `'ignore'` | 丢弃所有输入输出 |

```js
// inherit：实时透传，适合需要用户看到进度的命令
stdio: 'inherit'

// pipe：捕获输出，适合需要处理命令结果的场景
stdio: 'pipe'
child.stdout.on('data', (data) => {
  result += data.toString();
});
```

> **注意**：使用 `stdio: 'inherit'` 时，**无法**通过 `child.stdout` 捕获输出内容到变量，因为输出已直接透传给父进程终端。

### 2.4 shell: true 的作用

```js
spawn(cmd, args, { shell: true })
```

- `shell: true` 时，命令通过系统 Shell（macOS/Linux 用 `/bin/sh`，Windows 用 `cmd.exe`）来执行
- 好处：支持 Shell 语法，如管道 `|`、重定向 `>`、`&&` 连接命令
- 例如：`echo -e "n\nn" | pnpm create vite ...` 中的管道 `|` 必须有 `shell: true` 才能正常工作

### 2.5 error 事件 vs close 事件

```js
// error 事件：进程启动失败（命令不存在、权限不足等）
child.on('error', (error) => {
  errorMsg = error.message;
});

// close 事件：进程正常/异常退出，code 是退出码
child.on('close', (code) => {
  if (code === 0) {
    // 成功
  } else {
    // 失败，code 为非零值
  }
});
```

| 事件 | 触发时机 | 参数 |
|------|---------|------|
| `error` | 进程**无法启动**时 | `Error` 对象 |
| `close` | 进程**退出后**（无论成功失败） | `code`（退出码）, `signal`（信号名） |
| `exit` | 进程**退出时**（流可能未关闭） | `code`, `signal` |

### 2.6 退出码（Exit Code）规范

| 退出码 | 含义 |
|--------|------|
| `0` | 成功 |
| `1` | 通用错误 |
| `2` | 命令用法错误 |
| 其他非零 | 各程序自定义的错误码 |

---

## 三、阶段二：构建四个 LangChain 工具（all-tools.mjs）

### 3.1 工具模式回顾

`all-tools.mjs` 中的四个工具都使用 `tool()` 函数定义（第一篇已详解），统一格式如下：

```js
const myTool = tool(
  async (params) => { /* 执行逻辑，返回字符串结果 */ },
  {
    name: 'tool_name',       // 模型识别工具的唯一标识
    description: '工具功能描述', // 模型据此决定何时调用
    schema: z.object({ ... }), // 用 Zod 定义入参结构
  }
);
```

### 3.2 readFileTool — 读取文件

```js
const readFileTool = tool(
  async ({ filePath }) => {
    const content = await fs.readFile(filePath, 'utf-8');
    return `文件内容:\n${content}`;
  },
  {
    name: 'read_file',
    description: '读取指定路径的文件内容',
    schema: z.object({
      filePath: z.string().describe('文件路径'),
    }),
  }
);
```

**知识点**：`fs.readFile(path, encoding)` 第二个参数指定编码为 `'utf-8'`，返回字符串；不传编码则返回 `Buffer`（二进制）。

### 3.3 writeFileTool — 写入文件（自动创建目录）

```js
const writeFileTool = tool(
  async ({ filePath, content }) => {
    const dir = path.dirname(filePath);
    await fs.mkdir(dir, { recursive: true }); // 递归创建目录
    await fs.writeFile(filePath, content, 'utf-8');
    return `文件写入成功: ${filePath}`;
  },
  ...
);
```

**关键细节**：

| 代码 | 说明 |
|------|------|
| `path.dirname(filePath)` | 提取文件所在目录路径，如 `'src/App.tsx'` → `'src'` |
| `fs.mkdir(dir, { recursive: true })` | 递归创建目录，目录已存在时不报错（等同于 `mkdir -p`） |
| `fs.writeFile(path, content, 'utf-8')` | 写入字符串内容，文件不存在自动创建，已存在则覆盖 |

### 3.4 executeCommandTool — 执行命令（核心工具）

这是最复杂的工具，将 `spawn` 包装成 `Promise`：

```js
const executeCommandTool = tool(
  async ({ command, workingDirectory }) => {
    const cwd = workingDirectory || process.cwd();

    return new Promise((resolve, reject) => {
      const [cmd, ...args] = command.split(' ');

      const child = spawn(cmd, args, {
        cwd,
        stdio: 'inherit',
        shell: true,
      });

      let errorMsg = '';
      child.on('error', (error) => { errorMsg = error.message; });
      child.on('close', (code) => {
        if (code === 0) {
          resolve(`命令执行成功: ${command}`);
        } else {
          resolve(`命令执行失败，退出码: ${code}`);
        }
      });
    });
  },
  {
    schema: z.object({
      command: z.string().describe('要执行的命令'),
      workingDirectory: z.string().optional().describe('工作目录（推荐指定）'),
    }),
  }
);
```

**设计亮点：**

1. **spawn → Promise 包装**：`spawn` 基于事件回调，用 `new Promise` 包装后可以 `await` 等待命令执行完毕
2. **workingDirectory 参数**：让 AI 指定工作目录，避免 `cd` 命令带来的路径混乱
3. **失败时用 resolve 而非 reject**：工具返回失败信息给 AI 而不是抛出异常，让 AI 有机会调整策略重试
4. **执行成功后的提示文本**：返回值中告诉 AI "如需继续在此目录操作，请使用 workingDirectory 参数"，引导 AI 正确行为

### 3.5 listDirectoryTool — 列出目录

```js
const listDirectoryTool = tool(
  async ({ directoryPath }) => {
    const files = await fs.readdir(directoryPath);
    return `目录内容:\n${files.map(f => `- ${f}`).join('\n')}`;
  },
  ...
);
```

`fs.readdir(path)` 返回目录内文件名数组（字符串数组，不含子路径）。

### 3.6 四个工具汇总对比

| 工具 | 底层 API | 入参 | 用途 |
|------|---------|------|------|
| `read_file` | `fs.readFile` | `filePath` | 读取文件内容 |
| `write_file` | `fs.mkdir` + `fs.writeFile` | `filePath`, `content` | 写入/创建文件 |
| `execute_command` | `child_process.spawn` | `command`, `workingDirectory?` | 执行 Shell 命令 |
| `list_directory` | `fs.readdir` | `directoryPath` | 列出目录内容 |

---

## 四、阶段三：mini-cursor Agent 实现（mini-cursor.mjs）

### 4.1 绑定工具到模型

```js
const tools = [readFileTool, writeFileTool, executeCommandTool, listDirectoryTool];
const modelWithTools = model.bindTools(tools);
```

`bindTools()` 将工具的 Schema（名称、描述、参数结构）序列化后附加到每次请求中，告诉大模型"你现在可以使用这些工具"。模型收到后会在需要时返回 `tool_calls` 而非直接回答。

### 4.2 ReAct 循环核心实现

ReAct 是 Agent 的基础模式：**Re**ason（推理）→ **Act**（调用工具）→ **Observe**（观察结果）→ 循环。

```js
async function runAgentWithTools(query, maxIterations = 30) {
  const messages = [
    new SystemMessage(`...系统提示...`),
    new HumanMessage(query)
  ];

  for (let i = 0; i < maxIterations; i++) {
    const response = await modelWithTools.invoke(messages); // Reason
    messages.push(response);

    // 没有工具调用 → 任务完成，输出最终回复
    if (!response.tool_calls || response.tool_calls.length === 0) {
      return response.content;
    }

    // 有工具调用 → 执行工具（Act + Observe）
    for (const toolCall of response.tool_calls) {
      const foundTool = tools.find(t => t.name === toolCall.name);
      if (foundTool) {
        const toolResult = await foundTool.invoke(toolCall.args); // Act
        messages.push(new ToolMessage({      // Observe
          content: toolResult,
          tool_call_id: toolCall.id,
        }));
      }
    }
  }
}
```

### 4.3 messages 数组的演进过程

messages 数组是整个 Agent 的"记忆"，随着每轮循环不断追加：

```mermaid
flowchart TD
    A["[SystemMessage, HumanMessage]"] --> B["invoke → AIMessage(tool_calls)"]
    B --> C["push AIMessage"]
    C --> D["执行工具 → toolResult"]
    D --> E["push ToolMessage(content, tool_call_id)"]
    E --> F{"还有更多\ntool_calls?"}
    F -- 是 --> D
    F -- 否 --> G["invoke → AIMessage(content)"]
    G --> H{"response.tool_calls\n为空?"}
    H -- 是 --> I["返回最终回答"]
    H -- 否 --> D
```

完整消息数组结构示例（执行一轮工具调用后）：

```
messages = [
  SystemMessage("你是项目管理助手..."),
  HumanMessage("创建 React TodoList 项目"),
  AIMessage({ tool_calls: [{ name: "execute_command", args: {...}, id: "call_1" }] }),
  ToolMessage({ content: "命令执行成功", tool_call_id: "call_1" }),
  AIMessage({ tool_calls: [{ name: "write_file", args: {...}, id: "call_2" }] }),
  ToolMessage({ content: "文件写入成功", tool_call_id: "call_2" }),
  ...
  AIMessage({ content: "项目已创建完成，服务已启动..." })  // 最终回答
]
```

### 4.4 tool_call_id 的作用

```js
messages.push(new ToolMessage({
  content: toolResult,
  tool_call_id: toolCall.id,  // 必须与 AIMessage 中的 id 一一对应
}));
```

`tool_call_id` 是 AI 请求和工具结果的"配对凭证"：
- AI 发出工具调用时带一个唯一 `id`
- 工具结果必须用相同的 `id` 回传
- 模型据此区分"哪个结果对应哪次调用"（一次可能调用多个工具）

### 4.5 maxIterations 防死循环

```js
async function runAgentWithTools(query, maxIterations = 30) {
  for (let i = 0; i < maxIterations; i++) {
    ...
  }
  // 超出迭代次数后返回最后一条消息
  return messages[messages.length - 1].content;
}
```

设置最大迭代次数是 Agent 的安全机制：防止 AI 陷入无限循环（如反复调用同一工具解决不了问题）导致 API 费用失控。

### 4.6 System Prompt 工程：用文字约束 AI 行为

mini-cursor 的系统提示中有一段精心设计的规则：

```
重要规则 - execute_command：
- workingDirectory 参数会自动切换到指定目录
- 当使用 workingDirectory 时，绝对不要在 command 中使用 cd
- 错误示例: { command: "cd react-todo-app && pnpm install", workingDirectory: "react-todo-app" }
  这是错误的！因为 workingDirectory 已经在 react-todo-app 目录了
- 正确示例: { command: "pnpm install", workingDirectory: "react-todo-app" }
```

**为什么要这样写？**

AI 模型从大量代码数据中学习，天然倾向于写 `cd xxx && command` 这种习惯写法。但这会导致路径错误：`workingDirectory: "react-todo-app"` 已经切换到该目录，再 `cd react-todo-app` 会报"目录不存在"。

Prompt 工程的本质：**用人类语言补充代码逻辑无法表达的约束**。

---

## 五、完整架构流程图

### Agent 执行流程

```mermaid
flowchart TD
    userQuery["用户输入任务"] --> initMessages["初始化 messages\n[System, Human]"]
    initMessages --> invoke["modelWithTools.invoke(messages)"]
    invoke --> hasToolCalls{"response.tool_calls\n不为空?"}
    
    hasToolCalls -- 否 --> finalAnswer["输出最终回复\nreturn response.content"]
    
    hasToolCalls -- 是 --> pushAI["push AIMessage\n(含 tool_calls)"]
    pushAI --> execTools["遍历 tool_calls\n执行每个工具"]
    
    execTools --> readFile["read_file\nfs.readFile"]
    execTools --> writeFile["write_file\nfs.writeFile"]
    execTools --> execCmd["execute_command\nspawn()"]
    execTools --> listDir["list_directory\nfs.readdir"]
    
    readFile --> pushTool["push ToolMessage\n(content + tool_call_id)"]
    writeFile --> pushTool
    execCmd --> pushTool
    listDir --> pushTool
    
    pushTool --> checkIter{"超过\nmaxIterations?"}
    checkIter -- 否 --> invoke
    checkIter -- 是 --> returnLast["返回最后一条消息"]
```

### execute_command 内部流程

```mermaid
flowchart TD
    toolInvoke["tool.invoke(args)"] --> parseCwd["解析 cwd\nworkingDirectory || process.cwd()"]
    parseCwd --> splitCmd["解析命令\ncommand.split(' ')"]
    splitCmd --> spawnChild["spawn(cmd, args, { cwd, stdio:'inherit', shell:true })"]
    spawnChild --> newPromise["包装为 Promise"]
    newPromise --> onError["监听 error 事件\n记录错误信息"]
    newPromise --> onClose["监听 close 事件\n获取退出码"]
    onClose --> exitCode{"code === 0?"}
    exitCode -- 是 --> resolveOk["resolve('命令执行成功')"]
    exitCode -- 否 --> resolveFail["resolve('命令执行失败')"]
```

---

## 六、知识点汇总与易错点

### 6.1 child_process 相关

| 易错点 | 正确做法 |
|--------|---------|
| 用 `exec` 执行长时间命令 | 改用 `spawn`，避免 maxBuffer 溢出 |
| `stdio: 'inherit'` 时尝试捕获输出 | 改用 `stdio: 'pipe'`，监听 `child.stdout.on('data', ...)` |
| `shell: false` 时使用管道 `\|` 符号 | 必须设置 `shell: true` |
| 监听 `exit` 而不是 `close` | 优先用 `close`，确保所有流都已关闭 |

### 6.2 工具设计相关

| 易错点 | 正确做法 |
|--------|---------|
| 工具 `throw error` 导致 Agent 崩溃 | 捕获错误后 `return` 错误信息字符串，让 AI 知道出了什么问题 |
| `fs.mkdir` 目录已存在报错 | 加 `{ recursive: true }` 选项，幂等安全 |
| `path.join` vs `path.resolve` 混用 | 拼接相对路径用 `path.join`，转绝对路径用 `path.resolve` |

### 6.3 Agent 设计相关

| 易错点 | 正确做法 |
|--------|---------|
| `workingDirectory` 与 `cd` 混用 | 通过 System Prompt 明确禁止，并给出正反例 |
| `tool_call_id` 不对应 | 严格用 `toolCall.id` 填入 `ToolMessage`，顺序不能乱 |
| 不设 `maxIterations` | 必须设置，防止 AI 无限循环 |
| System Prompt 过于简短 | 对 AI 容易出错的行为，要用反例明确说明 |

### 6.4 关键 API 速查

```js
// child_process
import { spawn } from 'node:child_process';
spawn(cmd, args, { cwd, stdio: 'inherit', shell: true });

// fs/promises
import fs from 'node:fs/promises';
await fs.readFile(filePath, 'utf-8');
await fs.writeFile(filePath, content, 'utf-8');
await fs.mkdir(dir, { recursive: true });
await fs.readdir(directoryPath);

// LangChain 消息类型
import { HumanMessage, SystemMessage, ToolMessage } from '@langchain/core/messages';
new ToolMessage({ content: result, tool_call_id: toolCall.id });

// LangChain 工具绑定
const modelWithTools = model.bindTools(tools);
const response = await modelWithTools.invoke(messages);
response.tool_calls  // 工具调用数组，为空时任务完成
```

---

## 七、阶段总结

本次学习完成了从"单工具 Agent"到"多工具自主 Agent"的跨越：

```
hello-langchain.mjs     →   tool-file-read.mjs   →   mini-cursor.mjs
基础对话                    单工具 + ReAct 雏形       多工具 + 完整 ReAct 循环
无工具                      1 个工具                  4 个工具
                            读文件                    读/写/执行/列目录
                                                      System Prompt 工程
                                                      child_process 模块
```

**核心收获**：
1. `child_process.spawn` 是 Node.js 执行外部命令的最佳实践，`Promise` 包装使其融入 async/await 体系
2. LangChain 的工具系统（`tool()` + `bindTools()` + `ToolMessage`）是构建 Agent 的核心三件套
3. ReAct 循环本质上是一个 `while` 循环：messages 数组不断追加，直到 AI 不再调用工具
4. System Prompt 工程与代码同等重要——代码定义工具能力，Prompt 定义 AI 的使用规范
