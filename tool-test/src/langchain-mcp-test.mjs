import 'dotenv/config';
import { MultiServerMCPClient } from '@langchain/mcp-adapters';
import { ChatOpenAI } from '@langchain/openai';
import chalk from 'chalk';
import { HumanMessage, SystemMessage, ToolMessage } from '@langchain/core/messages';

/**
 * LangChain 接入 MCP Server 示例
 *
 * MCP（Model Context Protocol）是跨进程调用 Tool 的标准协议：
 *   - 本地进程：通过 stdio（标准输入/输出管道）通信
 *   - 远程进程：通过 HTTP/SSE 通信
 *
 * 在 LangChain 里，用 @langchain/mcp-adapters 的 MultiServerMCPClient 把 MCP Server
 * 暴露的 Tool 封装成标准 LangChain Tool，之后的用法和普通 Tool 完全一样。
 *
 * 跨进程意味着不限语言——同一个 MCP Server 可以被任意 MCP Client 接入：
 *   Cursor IDE（配置 mcp.json）、LangChain Agent（本文件）、Claude Desktop……
 */

// ─────────────────────────────────────────────
// 第一步：初始化 LLM 模型
// 此时模型还不知道有哪些工具，只是一个纯粹的 LLM 实例
// ─────────────────────────────────────────────
const model = new ChatOpenAI({ 
    modelName: "qwen-plus",
    apiKey: process.env.OPENAI_API_KEY,
    configuration: {
        baseURL: process.env.OPENAI_BASE_URL,
    },
});

// ─────────────────────────────────────────────
// 第二步：创建 MCP 客户端
// mcpServers 的结构与 Cursor 的 mcp.json 字段完全对应：
//   command + args → 告诉客户端如何启动 MCP Server 子进程
// 此时还未真正启动子进程，只是声明配置
// ─────────────────────────────────────────────
const mcpClient = new MultiServerMCPClient({
    mcpServers: {
        'my-mcp-server': {
            command: "node",
            args: [
                "/Users/dxy1/Documents/AI/Agent 开发学习/tool-test/src/my-mcp-server.mjs"
            ]
        }
    }
});

// ─────────────────────────────────────────────
// 第三步：获取工具列表并绑定到模型
// getTools() 会真正启动 my-mcp-server.mjs 子进程，发送 tools/list 请求，
// 把 MCP 协议格式的工具描述转换为 LangChain 的 Tool 对象数组。
//
// bindTools(tools) 把工具的名称和 inputSchema 注入到每次 LLM 请求的系统提示中，
// 让 AI 知道"我可以调用哪些工具、参数格式是什么"。
// 返回 modelWithTools：之后用它 invoke，AI 才能决策是否调用工具。
// ─────────────────────────────────────────────
const tools = await mcpClient.getTools();
const modelWithTools = model.bindTools(tools);

// ─────────────────────────────────────────────
// 第四步：读取 MCP Server 的 Resource，作为系统提示注入上下文
// listResources() → 返回 { serverName: [resource1, resource2, ...] }
// readResource(serverName, uri) → 读取指定 Resource 的实际文本内容
//
// 这里把所有 Resource（"使用指南"等）的文本拼接起来，
// 后续作为 SystemMessage 传给模型，相当于让 AI 先读一遍说明书。
// （Cursor 的 AI 可以主动订阅 Resource，LangChain 需要我们手动注入）
// ─────────────────────────────────────────────
const res = await mcpClient.listResources();

let resourceContent = '';
for (const [serverName, resources] of Object.entries(res)) {
    for (const resource of resources) {
        const content = await mcpClient.readResource(serverName, resource.uri);
        resourceContent += content[0].text;
    }
}

// ─────────────────────────────────────────────
// 第五步：定义 Agent 循环（ReAct 模式）
// ReAct = Reason（推理）+ Act（行动）
//
// 每轮循环：
//   invoke → AI 返回 response
//     ├── 无 tool_calls → AI 已得出最终答案，退出循环
//     └── 有 tool_calls → 逐个执行工具，把结果作为 ToolMessage 追加到 messages，继续下一轮
//
// messages 中的消息类型：
//   SystemMessage  → 系统提示（Resource 内容）
//   HumanMessage   → 用户问题
//   AIMessage      → AI 回复，可能包含 tool_calls 字段
//   ToolMessage    → 工具执行结果，必须带 tool_call_id 与对应的 AI 请求匹配
//
// maxIterations 是安全上限，防止工具调用出错时陷入死循环
// ─────────────────────────────────────────────
async function runAgentWithTools(query, maxIterations = 30) {
    const messages = [
        new SystemMessage(resourceContent),  // Resource 内容作为系统提示
        new HumanMessage(query)              // 用户问题
    ];

    for (let i = 0; i < maxIterations; i++) {
        console.log(chalk.bgGreen(`⏳ 正在等待 AI 思考...`));
        const response = await modelWithTools.invoke(messages);
        messages.push(response);

        // 没有工具调用 → AI 直接给出最终答案，退出循环
        if (!response.tool_calls || response.tool_calls.length === 0) {
            console.log(`\n✨ AI 最终回复:\n${response.content}\n`);
            return response.content;
        }

        console.log(chalk.bgBlue(`🔍 检测到 ${response.tool_calls.length} 个工具调用`));
        console.log(chalk.bgBlue(`🔍 工具调用: ${response.tool_calls.map(t => t.name).join(', ')}`));

        // 有工具调用 → 逐个找到对应 Tool 执行，把结果追加到 messages
        // foundTool.invoke() 内部通过 MCP 协议（JSON-RPC over stdio）向 Server 发送 tools/call 请求
        for (const toolCall of response.tool_calls) {
            const foundTool = tools.find(t => t.name === toolCall.name);
            if (foundTool) {
                const toolResult = await foundTool.invoke(toolCall.args);
                // tool_call_id 必须与 AI 请求中的 id 对应，模型靠这个 id 匹配"哪个工具返回了什么"
                messages.push(new ToolMessage({
                    content: toolResult,
                    tool_call_id: toolCall.id,
                }));
            }
        }
        // 继续下一轮，AI 看到工具结果后再决策
    }

    return messages[messages.length - 1].content;
}


// await runAgentWithTools("查一下用户 002 的信息");
await runAgentWithTools("MCP Server 的使用指南是什么");

// ─────────────────────────────────────────────
// 最后：关闭 MCP 客户端
// 必须显式调用，否则 my-mcp-server.mjs 子进程会持续占用资源，
// Node.js 进程也不会正常退出（因为子进程的 stdio 管道还保持打开）
// ─────────────────────────────────────────────
await mcpClient.close();