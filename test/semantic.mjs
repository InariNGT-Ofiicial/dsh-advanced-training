import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { prepareSemantic, readSemantic } from '../src/gsv-semantic.js';
import { createTrainingHub } from '../src/training-hub.js';
import { preflight, PREP_ARTIFACTS } from '../vendor/anime-voice/plugins/tts-train-pipeline/src/gsv.js';

const dir = mkdtempSync(join(tmpdir(), 'gsv-semantic-'));
const part = join(dir, PREP_ARTIFACTS.semanticPart);
const final = join(dir, PREP_ARTIFACTS.semantic);
const header = 'item_name\tsemantic_audio';
const data = 'first.wav\t49 4\nsecond.wav\t2 9';
const run = (raw, ok = true) => prepareSemantic(part, final, async () => {
  if (raw != null) writeFileSync(part, raw);
  return { ok, exitCode: ok ? 0 : 1 };
});

try {
  for (const raw of [data, '\uFEFF' + header + '\r\n' + data + '\r\n']) {
    const result = await run(raw);
    assert.equal(result.semanticRows, 2);
    assert.equal(readFileSync(final, 'utf8'), header + '\n' + data + '\n');
    assert.equal(existsSync(part), false);
  }
  for (const raw of [null, '', header, data + '\n' + data, 'bad.wav\t1 x', header + '\n' + header]) {
    assert.equal((await run(raw)).ok, false);
    assert.deepEqual(readSemantic(final), data.split('\n'));
    rmSync(part, { force: true });
  }
  assert.equal((await run('partial.wav\t1', false)).ok, false);
  assert.equal((await run(data)).ok, false); // Leftover partial output cannot pass on retry.
  assert.deepEqual(readSemantic(final), data.split('\n'));
  rmSync(part);
  const cfg = { expDir: dir, gsvDir: dir, gsvEnv: 'mock', version: 'v2', pretrainedS1: final };
  for (const folder of [PREP_ARTIFACTS.hubert, PREP_ARTIFACTS.wav32k]) {
    mkdirSync(join(dir, folder));
    writeFileSync(join(dir, folder, 'sample'), 'fixture');
  }
  writeFileSync(join(dir, PREP_ARTIFACTS.text), 'fixture');
  assert.equal(preflight(cfg, { phase: 's1' }).ok, true);
  writeFileSync(part, 'interrupted.wav\t1');
  assert.equal(preflight(cfg, { phase: 's1' }).ok, false);
  rmSync(part);
  writeFileSync(final, data);
  assert.equal(preflight(cfg, { phase: 's1' }).ok, false);
  assert.equal(readFileSync(final, 'utf8'), data);

  // Exercise the unified route with an isolated, intentionally incomplete backend.
  const prep = join(dir, 'GPT_SoVITS', 'prepare_datasets');
  mkdirSync(prep, { recursive: true });
  for (const f of ['webui.py', 'GPT_SoVITS/s2_train.py', 'GPT_SoVITS/s1_train.py'])
    writeFileSync(join(dir, f), '');
  for (const f of ['1-get-text.py', '2-get-hubert-wav32k.py', '3-get-semantic.py'])
    writeFileSync(join(prep, f), '');
  const exp = join(dir, 'logs', 'fixture');
  mkdirSync(exp, { recursive: true });
  writeFileSync(join(exp, PREP_ARTIFACTS.semantic), data);
  const ctx = { logger: { info() {}, warn() {}, error() {} }, get: () => ({ register() {} }) };
  const hub = await createTrainingHub(ctx, { workRoot: dir, songRoot: dir, gsvDir: dir,
    gsvEnv: join(dir, 'webui.py'), expName: 'fixture' });
  const result = await hub.execute({ route: 'gsv', action: 'run', params: { phase: 's2' } });
  assert.equal(result.ok, false);
  assert.match(result.rendered, /语义表缺少表头/);
  console.log('GSV semantic TSV: header, first row, malformed/stale output, failed extraction and s1 preflight passed');
} finally {
  rmSync(dir, { recursive: true, force: true });
}
