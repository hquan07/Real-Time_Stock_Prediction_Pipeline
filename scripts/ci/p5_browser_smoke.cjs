const { createRequire } = require('node:module');
const path = require('node:path');
const projectRequire = createRequire(path.resolve('apps/web/package.json'));
const { chromium } = projectRequire('playwright');
const fs = require('node:fs');
const assert = require('node:assert/strict');
(async () => {
 const tokens=JSON.parse(fs.readFileSync(path.join(process.env.P5_TEST_DIR,'access/tokens.json'),'utf8'));
 const browser=await chromium.launch({headless:true,...(process.env.P5_CHROME ? {executablePath:process.env.P5_CHROME} : {})});
 try {
  for(const width of [1440,390]) {
   const page=await browser.newPage({viewport:{width,height:1000}});
   await page.goto(process.env.P5_TEST_URL,{waitUntil:'domcontentloaded'});
   await page.locator('.js-plotly-plot').waitFor();
   assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'overview mobile overflow');
   await page.getByRole('button',{name:'Portfolio',exact:true}).click();
   await page.getByText('Sign in to view your portfolio.').waitFor();
   await page.getByLabel('Access token').fill(tokens.alice);
   await page.getByLabel('Access token').press('Enter');
   await page.getByText('Signed in as alice').waitFor();
   await page.getByRole('heading',{name:'Current Holdings'}).waitFor();
   await page.getByRole('cell',{name:'P5TEST',exact:true}).waitFor();
   await page.getByRole('button',{name:'Price Alerts',exact:true}).click();
   await page.getByLabel('Target price').fill('250');
   const saved=page.waitForResponse(r=>r.url().endsWith('/api/v1/alerts')&&r.request().method()==='POST');
   await page.getByRole('button',{name:'Save alert'}).click();
   assert.equal((await saved).status(),201);
   await page.getByRole('button',{name:'Pause P5TEST alert'}).first().waitFor();
   await page.getByRole('button',{name:'Pause P5TEST alert'}).first().click();
   await page.getByRole('button',{name:'Resume P5TEST alert'}).first().waitFor();
   await page.reload({waitUntil:'domcontentloaded'});
   await page.getByLabel('Access token').fill(tokens.alice);
   await page.getByLabel('Access token').press('Enter');
   await page.getByText('Signed in as alice').waitFor();
   await page.getByRole('button',{name:'Price Alerts',exact:true}).click();
   await page.getByRole('button',{name:'Resume P5TEST alert'}).first().waitFor();
   if(width===390) {
     await page.screenshot({path:path.join(process.env.P5_TEST_DIR,'alerts-mobile.png'),fullPage:true});
     assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'mobile overflow');
   }
   await page.getByRole('button',{name:'System Status'}).click();
   await page.getByText('Database backup verified').waitFor();
   await page.getByRole('button',{name:'ML Predictions'}).click();
   await page.getByText('P3/P4 model release gate is pending').waitFor();
   await page.getByRole('button',{name:'Sign out',exact:true}).click();
   await page.getByText('Sign in to view model research.').waitFor();
   await page.getByLabel('Access token').fill(tokens.bob);
   await page.getByLabel('Access token').press('Enter');
   await page.getByText('Signed in as bob').waitFor();
   await page.getByRole('button',{name:'Price Alerts',exact:true}).click();
   await page.getByText('No alerts on this page.').waitFor();
   await page.close(); console.log(width+'px auth, portfolio, alert persistence, operations and model gate passed');
  }
 } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
