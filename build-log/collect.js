// Measures the Hivedesk build of this project. Read-only; takes timestamps and token counts only,
// never message text. Run: node build-log/collect.js  ->  writes build-log/metrics.md and metrics.json
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const hive = path.join(os.homedir(), 'OneDrive', 'Documents', 'Hivedesk', 'hive');
const projects = path.join(os.homedir(), '.claude', 'projects');
const root = path.join(__dirname, '..');
const SINCE = '2026-12-21T19:01:00Z'; // first GraphRAG hire

const lines = (f) => fs.readFileSync(f, 'utf8').split('\n').filter(Boolean)
  .map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);

const log = lines(path.join(hive, 'log.jsonl')).filter((e) => e.ts >= SINCE);

// session ids per agent, including archived ones (from the registry)
const registry = JSON.parse(fs.readFileSync(path.join(hive, 'registry.json'), 'utf8')).agents;
const hired = new Set(log.filter((e) => e.type === 'agent-hired').map((e) => e.agent).concat('orion'));

function transcripts(sessionId) {
  const out = [];
  for (const dir of fs.readdirSync(projects)) {
    const main = path.join(projects, dir, `${sessionId}.jsonl`);
    if (fs.existsSync(main)) out.push(main);
    const sub = path.join(projects, dir, sessionId, 'subagents'); // advisors and sub-agents
    if (fs.existsSync(sub)) for (const f of fs.readdirSync(sub)) if (f.endsWith('.jsonl')) out.push(path.join(sub, f));
  }
  return out;
}

const agents = registry.filter((a) => hired.has(a.id) && a.sessionId).map((a) => {
  const byMessage = new Map(); // one API message is written once per content block: count it once
  for (const f of transcripts(a.sessionId)) {
    for (const r of lines(f)) {
      const u = r.message && r.message.usage;
      if (u && r.timestamp >= SINCE) byMessage.set(r.message.id, { u, model: r.message.model, ts: r.timestamp });
    }
  }
  const t = { id: a.id, calls: byMessage.size, input: 0, output: 0, cacheWrite: 0, cacheRead: 0, models: new Set(), first: '', last: '' };
  for (const { u, model, ts } of byMessage.values()) {
    t.input += u.input_tokens || 0;
    t.output += u.output_tokens || 0;
    t.cacheWrite += u.cache_creation_input_tokens || 0;
    t.cacheRead += u.cache_read_input_tokens || 0;
    if (model) t.models.add(model);
    if (!t.first || ts < t.first) t.first = ts;
    if (ts > t.last) t.last = ts;
  }
  return { ...t, models: [...t.models] };
});

function count(dir) {
  let files = 0, loc = 0;
  const walk = (d) => {
    if (!fs.existsSync(d)) return;
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) { if (e.name !== '__pycache__') walk(p); } else if (e.name.endsWith('.py')) {
        files += 1;
        loc += fs.readFileSync(p, 'utf8').split('\n').filter((l) => l.trim()).length;
      }
    }
  };
  walk(path.join(root, dir));
  return { files, loc };
}

const n = (type) => log.filter((e) => e.type === type).length;
const metrics = {
  takenAt: new Date().toISOString(),
  events: { messages: n('message'), hires: n('agent-hired'), agentExits: n('agent-exited'), archived: n('agent-archived') },
  agents,
  code: { src: count('src'), tests: count('tests') },
};
fs.writeFileSync(path.join(__dirname, 'metrics.json'), JSON.stringify(metrics, null, 2));

const k = (x) => x.toLocaleString('en-US');
const rows = agents.map((a) => `| ${a.id} | ${a.calls} | ${k(a.input)} | ${k(a.output)} | ${k(a.cacheWrite)} | ${k(a.cacheRead)} | ${a.models.join(', ')} |`);
fs.writeFileSync(path.join(__dirname, 'metrics.md'), `# Build metrics (${metrics.takenAt})

Since the team was first hired. Messages ${metrics.events.messages}, hires ${metrics.events.hires}, agent exits ${metrics.events.agentExits}, archived ${metrics.events.archived}.
Python in src: ${metrics.code.src.files} files, ${k(metrics.code.src.loc)} non-blank lines. Tests: ${metrics.code.tests.files} files, ${k(metrics.code.tests.loc)} lines.

| agent | API calls | input | output | cache write | cache read | model |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
${rows.join('\n')}

Not included: the assistant session that wrote the initial scaffold and documents (milestone M0).
`);
console.log(fs.readFileSync(path.join(__dirname, 'metrics.md'), 'utf8'));
