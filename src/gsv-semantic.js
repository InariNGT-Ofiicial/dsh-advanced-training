import { randomUUID } from 'node:crypto';
import { existsSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';

const header = 'item_name\tsemantic_audio';

// s1 uses pandas.read_csv with its default header inference. A bare part loses row 1.
export function readSemantic(file, requireHeader = true) {
  const lines = readFileSync(file, 'utf8').replace(/^\uFEFF/, '').split(/\r?\n/).filter(x => x.trim());
  if (lines[0] === header) lines.shift();
  else if (requireHeader) throw new Error('语义表缺少表头，请重新执行 gsv/preprocess stage=semantic');
  if (!lines.length) throw new Error('语义表无数据');
  const names = new Set();
  for (const [i, line] of lines.entries()) {
    const [name, tokens, extra] = line.split('\t');
    if (!name.trim() || extra !== undefined || !/^\d+( \d+)*$/.test(tokens ?? ''))
      throw new Error('语义表第 ' + (i + 1) + ' 条数据格式错误');
    if (names.has(name)) throw new Error('语义表出现重复样本，第 ' + (i + 1) + ' 条');
    names.add(name);
  }
  return lines;
}

export async function prepareSemantic(part, final, run) {
  // Upstream skips extraction when a previous part exists, even after an interruption.
  if (existsSync(part)) {
    return { ok: false, exitCode: null, ms: 0, stderr: '检测到遗留语义分片，请先移出实验目录再重试 ' + part };
  }
  const result = await run();
  if (!result.ok) return result;
  const temp = final + '.' + randomUUID() + '.tmp';
  try {
    if (!existsSync(part)) throw new Error('预处理未生成新的语义分片');
    const rows = readSemantic(part, false);
    writeFileSync(temp, [header, ...rows, ''].join('\n'), { flag: 'wx', encoding: 'utf8' });
    renameSync(temp, final);
    rmSync(part);
    return { ...result, semanticRows: rows.length };
  } catch (err) {
    return { ...result, ok: false, stderr: [result.stderr, err.message].filter(Boolean).join('\n') };
  } finally {
    rmSync(temp, { force: true });
  }
}
