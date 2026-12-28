// CHROME=/path/to/chrome node test/shot.js <hash> <out.png> [width=1280] [height=900] [full|view] [dark]
// Serves site/ locally, opens the page at #hash, reports console errors, saves a screenshot.
const http = require('http'), fs = require('fs'), path = require('path');
let pw; try { pw = require('playwright'); } catch (e) { pw = require(path.join(require('child_process').execSync('npm root -g').toString().trim(), 'playwright')); }
const ROOT = path.join(__dirname, '..', 'site'), MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.csv': 'text/csv' };
const srv = http.createServer((req, res) => { const f = path.join(ROOT, decodeURIComponent(req.url.split('?')[0].replace(/^\/$/, '/index.html'))); fs.readFile(f, (e, d) => { if (e) { res.writeHead(404); res.end('nf'); } else { res.writeHead(200, { 'content-type': MIME[path.extname(f)] || 'application/octet-stream' }); res.end(d); } }); });
(async () => {
  const [hash = '', out = 'shot.png', w = '1280', h = '900', mode = 'view', scheme = 'light'] = process.argv.slice(2);
  await new Promise(r => srv.listen(0, r)); const port = srv.address().port;
  const browser = await pw.chromium.launch({ ...(process.env.CHROME ? { executablePath: process.env.CHROME } : {}), args: ['--no-sandbox'] });
  const page = await browser.newPage({ viewport: { width: +w, height: +h }, colorScheme: scheme === 'dark' ? 'dark' : 'light', deviceScaleFactor: 1 });
  const errs = [];
  page.on('console', m => { if (m.type() === 'error' && !/fonts\.g|u20_sts\.json/.test((m.location() || {}).url || '')) errs.push('console: ' + m.text()); });      // u20_sts.json is an optional file
  page.on('pageerror', e => errs.push('pageerror: ' + e.message));
  page.on('requestfailed', r => { if (!/fonts\.g/.test(r.url())) errs.push('requestfailed: ' + r.url()); });
  page.on('response', r => { if (r.status() >= 400 && !/u20_sts\.json/.test(r.url())) errs.push(`http ${r.status()}: ${r.url()}`); });
  await page.route(/fonts\.(googleapis|gstatic)\.com/, r => r.abort());
  await page.goto(`http://localhost:${port}/index.html${hash ? '#' + hash : ''}`, { waitUntil: 'networkidle' });
  await page.waitForTimeout(+process.env.WAIT || 1200);
  if (process.env.EVAL) { try { console.log('eval:', JSON.stringify(await page.evaluate(process.env.EVAL))); } catch (e) { errs.push('eval: ' + e.message); } }
  if (process.env.SEL) { const el = await page.$(process.env.SEL); if (el) await el.screenshot({ path: out }); else errs.push('selector not found: ' + process.env.SEL); }
  else await page.screenshot({ path: out, fullPage: mode === 'full' });
  const info = await page.evaluate(() => ({ h: document.documentElement.scrollHeight, labs: document.querySelectorAll('.lab').length, errBoxes: [...document.querySelectorAll('.err')].map(e => e.textContent), overflowX: document.documentElement.scrollWidth > window.innerWidth + 1 }));
  console.log(JSON.stringify(info)); console.log(errs.length ? errs.join('\n') : 'no console errors');
  await browser.close(); srv.close();
})();
