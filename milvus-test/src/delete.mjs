import "dotenv/config";
import { MilvusClient } from '@zilliz/milvus2-sdk-node';

const COLLECTION_NAME = 'ai_diary';

const client = new MilvusClient({
  address: 'localhost:19530'
});

async function main() {
  try {
    console.log('Connecting to Milvus...');
    await client.connectPromise;
    console.log('✓ Connected\n');

    // ─── Milvus 删除操作：通过 filter 表达式指定要删除的记录 ─────────────────
    // delete 接口不支持直接传 id 数组，统一通过 filter 表达式来描述删除条件
    // filter 表达式语法类似 Python：== / != / > / in / && / ||

    // ── 方式一：单条删除（按主键精确匹配）─────────────────────────────────────
    console.log('Deleting diary entry...');
    const deleteId = 'diary_005';

    const result = await client.delete({
      collection_name: COLLECTION_NAME,
      filter: `id == "${deleteId}"`   // 字符串值需要用双引号包裹
    });

    // delete_cnt 是实际删除的条数
    console.log(`✓ Deleted ${result.delete_cnt} record(s)`);
    console.log(`  ID: ${deleteId}\n`);

    // ── 方式二：批量删除（主键 in 列表）──────────────────────────────────────
    console.log('Batch deleting diary entries...');
    const deleteIds = ['diary_002', 'diary_003'];
    // 把 id 数组拼成 `"diary_002", "diary_003"` 格式，嵌入 in 表达式
    const idsStr = deleteIds.map(id => `"${id}"`).join(', ');

    const batchResult = await client.delete({
      collection_name: COLLECTION_NAME,
      filter: `id in [${idsStr}]`   // → id in ["diary_002", "diary_003"]
    });

    console.log(`✓ Batch deleted ${batchResult.delete_cnt} record(s)`);
    console.log(`  IDs: ${deleteIds.join(', ')}\n`);

    // ── 方式三：条件删除（按普通字段过滤）───────────────────────────────────
    // 不只能按主键删，任何字段都可以作为 filter 条件
    console.log('Deleting by condition...');
    const conditionResult = await client.delete({
      collection_name: COLLECTION_NAME,
      filter: `mood == "sad"`   // 删除所有 mood 字段值为 "sad" 的记录
    });

    console.log(`✓ Deleted ${conditionResult.delete_cnt} record(s) with mood="sad"\n`);

  } catch (error) {
    console.error('Error:', error.message);
  }
}

main();
