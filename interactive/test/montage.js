// CHROME=/path/to/chrome node test/montage.js <unit e.g. 02> <out.png> [selector] [cols=2] [scale=0.55]
// Loads a unit, reports console errors and lab/figure failures, and saves one contact sheet of its labs and figures.
const http = require('http'), fs = require('fs'), path = require('path');
let pw; try { pw = require('playwright'); } catch (e) { pw = require(path.join(require('child_process').execSync('npm root -g').toString().trim(), 'playwright')); }
const ROOT = path.join(__dirname, '..', 'site'), MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
const srv = http.createServer((req, res) => { const f = path.join(ROOT, decodeURIComponent(req.url.split('?')[0].replace(/^\/$/, '/index.html'))); fs.readFile(f, (e, d) => { if (e) { res.writeHead(404); res.end('nf'); } else { res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' }); res.end(d); } }); });
(async () => {
  const [unit, out = 'm.png', sel = '.lab, figure.fig', cols = '2', scale = '0.6'] = process.argv.slice(2);
  await new Promise(r => srv.listen(0, r)); const port = srv.address().port;
  const browser = await pw.chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : {}), args: ['--no-sandbox'] });
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: +scale, colorScheme: process.env.DARK ? 'dark' : 'light' }), page = await ctx.newPage();
  const errs = [];
  page.on('console', m => { if (m.type() === 'error' && !/fonts\.g|u20_sts\.json/.test((m.location() || {}).url || '')) errs.push('console: ' + m.text()); });      // u20_sts.json is an optional file
  page.on('pageerror', e => errs.push('pageerror: ' + e.message));
  page.on('response', r => { if (r.status() >= 400 && !/u20_sts\.json/.test(r.url())) errs.push(`http ${r.status()}: ${r.url()}`); });
  await page.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort());
  await page.goto(`http://localhost:${port}/index.html#unit-${unit}`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(+process.env.WAIT || 1500);
  if (process.env.EVAL) { try { const v = await page.evaluate(process.env.EVAL); if (v !== undefined) console.log('eval:', JSON.stringify(v)); await page.waitForTimeout(600); } catch (e) { errs.push('eval: ' + e.message); } }
  await page.addStyleTag({ content: '.bar{display:none!important}' });
  const info = await page.evaluate(() => ({ h: document.documentElement.scrollHeight, labs: document.querySelectorAll('.lab').length, figs: document.querySelectorAll('figure.fig').length, code: document.querySelectorAll('.code').length, quiz: document.querySelectorAll('.q').length, words: document.querySelector('.ub').innerText.split(/\s+/).length, errBoxes: [...document.querySelectorAll('.err')].map(e => e.textContent), overflowX: document.documentElement.scrollWidth > window.innerWidth + 1, links: [...document.querySelectorAll('.ub a[href^="http"]')].length }));
  const els = await page.$$(sel), shots = [];
  for (const el of els) { try { shots.push((await el.screenshot()).toString('base64')); } catch (e) { errs.push('shot: ' + e.message); } }
  const ctx2 = await browser.newContext({ viewport: { width: +cols * 720 + 20, height: 600 }, deviceScaleFactor: 1 }), pg2 = await ctx2.newPage();
  await pg2.setContent(`<body style="margin:0;background:#777;display:grid;grid-template-columns:repeat(${cols},minmax(0,1fr));gap:6px;padding:6px;align-items:start">${shots.map(s => `<img src="data:image/png;base64,${s}" style="max-width:100%;display:block">`).join('')}</body>`);
  await pg2.waitForTimeout(300);
  await pg2.screenshot({ path: out, fullPage: true });
  console.log(JSON.stringify(info)); console.log(errs.length ? errs.join('\n') : 'no console errors');
  await browser.close(); srv.close();
})();
