// CHROME=/path/to/chrome node test/explain_check.js [01 02 ... | notation glossary]
// Loads units and reference pages in a headless browser at desktop and phone width and reports what the plain-language layer
// could get wrong: formulas that KaTeX rejects, \( ... \) left untypeset, formula parts without a row in the symbol table
// (and rows without a part), missing glossary entries, console errors, horizontal overflow at 390 px, and formula lines that
// neither wrap nor shrink enough to fit a 390 px screen.
const http = require('http'), fs = require('fs'), path = require('path');
let pw; try { pw = require('playwright'); } catch (e) { pw = require(path.join(require('child_process').execSync('npm root -g').toString().trim(), 'playwright')); }
const ROOT = path.join(__dirname, '..', 'site'), MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
const srv = http.createServer((req, res) => { const f = path.join(ROOT, decodeURIComponent(req.url.split('?')[0].replace(/^\/$/, '/index.html'))); fs.readFile(f, (e, d) => { if (e) { res.writeHead(404); res.end('nf'); } else { res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' }); res.end(d); } }); });
const probe = () => {
  const out = { cards: document.querySelectorAll('.fx').length, hints: document.querySelectorAll('.gl').length, problems: [] };
  for (const e of document.querySelectorAll('.katex-error')) out.problems.push('KaTeX error: ' + e.textContent.slice(0, 80));
  for (const e of document.querySelectorAll('.ub p, .ub dd, .ub li, .ub td, .ub figcaption, .uh p')) if (e.textContent.includes('\\(') || e.textContent.includes('\\)')) out.problems.push('untypeset: ' + e.textContent.slice(0, 80));
  for (const e of document.querySelectorAll('.ub .err')) out.problems.push('error box: ' + e.textContent.slice(0, 80));
  for (const fx of document.querySelectorAll('.fx')) {
    const rows = new Set([...fx.querySelectorAll('dt[data-t]')].map(d => d.dataset.t)), parts = new Set([...fx.querySelectorAll('.eq [data-t]')].map(d => d.dataset.t));
    for (const k of rows) if (!parts.has(k)) out.problems.push(`${fx.id}: row "${k}" marks nothing in the formula`);
    for (const k of parts) if (!rows.has(k)) out.problems.push(`${fx.id}: part "${k}" has no row`);
    if (!fx.querySelector('h4')) out.problems.push(`${fx.id}: no title`); if (!fx.querySelector('.say')) out.problems.push(`${fx.id}: no "read it as"`); if (!fx.querySelector('.ex')) out.problems.push(`${fx.id}: no worked example`);
  }
  return out;
};
(async () => {
  const args = process.argv.slice(2), names = args.length ? args : [...fs.readdirSync(path.join(ROOT, 'units')).filter(f => /^u\d\d\.html$/.test(f)).map(f => f.slice(1, 3)), 'notation', 'glossary'];
  await new Promise(r => srv.listen(0, r)); const port = srv.address().port;
  const browser = await pw.chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : {}), args: ['--no-sandbox'] });
  let bad = 0;
  for (const name of names) {
    const hash = /^\d\d$/.test(name) ? 'unit-' + name : name, errs = [];
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.on('console', m => { if (m.type() === 'error' && !/fonts\.g|u20_sts\.json/.test((m.location() || {}).url || '')) errs.push('console: ' + m.text().slice(0, 160)); });
    page.on('pageerror', e => errs.push('pageerror: ' + e.message));
    page.on('response', r => { if (r.status() >= 400 && !/u20_sts\.json/.test(r.url())) errs.push(`http ${r.status()}: ${r.url()}`); });
    await page.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort());
    await page.goto(`http://localhost:${port}/index.html#${hash}`, { waitUntil: 'networkidle' }); await page.waitForTimeout(700);
    const info = await page.evaluate(probe);
    await page.setViewportSize({ width: 390, height: 800 }); await page.waitForTimeout(500);
    const wide = await page.evaluate(() => document.documentElement.scrollWidth);
    if (wide > 391) errs.push(`page is ${wide} px wide at a 390 px screen`);
    for (const id of await page.evaluate(() => [...document.querySelectorAll('.fx .eq, .demo .eq')].filter(e => e.scrollWidth > e.clientWidth + 1).map(e => (e.closest('.fx') || { id: 'the demo' }).id))) errs.push(`a formula line of ${id} does not fit a 390 px screen (it scrolls)`);
    const all = [...info.problems, ...errs]; bad += all.length;
    console.log(`${name.padEnd(9)} ${String(info.cards).padStart(2)} formula cards, ${String(info.hints).padStart(3)} word hints  ${all.length ? 'PROBLEMS' : 'ok'}`); for (const p of all) console.log('   ' + p);
    await page.close();
  }
  await browser.close(); srv.close(); console.log(bad ? `\n${bad} problem(s)` : '\nall clean'); process.exit(bad ? 1 : 0);
})();
