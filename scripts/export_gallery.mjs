// Serve web/ on localhost and install playwright. Encode output at 24 fps.
import {chromium} from 'playwright';
import {mkdirSync, existsSync} from 'node:fs';
import {join} from 'node:path';
const {CUBE_CHROME, URL='http://127.0.0.1:8765', OUTPUT='frames', WIDTH='1920', JOBS='1', RANK='0'} = process.env;
const browser=await chromium.launch({executablePath:CUBE_CHROME, args:[
  '--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader',
  '--disable-dev-shm-usage','--ignore-gpu-blocklist','--no-zygote'
]});
try {
  const page=await browser.newPage({viewport:{width:+WIDTH,height:+WIDTH*9/16},deviceScaleFactor:1});
  page.on('pageerror',console.error);
  page.on('requestfailed',r=>console.error(r.url().slice(0,120),r.failure()));
  await page.goto(URL+'/gallery.html?film=1');
  await page.waitForFunction(()=>!!window.exhibit,null,{timeout:90000});
  await page.evaluate(()=>document.fonts.ready);
  const count=await page.evaluate(()=>window.exhibit.end*24);
  mkdirSync(OUTPUT,{recursive:true});
  const start=Date.now();
  for(let i=+RANK; i<count; i+=+JOBS) {
    const path=join(OUTPUT, String(i).padStart(4,'0')+'.jpg');
    if(existsSync(path)) continue;
    await page.evaluate(t=>window.exhibit.draw(t),i/24);
    await page.screenshot({path,quality:96,type:'jpeg',timeout:45000});
    if(i%24<+JOBS) console.log(i, ((Date.now()-start)/1000).toFixed(1));
  }
  console.log(await page.evaluate(()=>window.exhibit.stage.getState()));
} finally {
  await browser.close();
}
