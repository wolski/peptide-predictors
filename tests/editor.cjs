// Offline acceptance check. Supply an HTML artifact and an empty scratch directory.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function test(file, scratch) {
  const browser = await chromium.launch({args:["--disable-background-networking","--disable-component-update"]});
  try {
    const page = await browser.newPage({offline:true,viewport:{width:1320,height:940}});
    page.setDefaultTimeout(3000);
    const issues=[];
    page.on("pageerror",e=>issues.push(e.message));
    page.on("request",r=>{ if(!r.url().startsWith("file:")) issues.push(r.url()); });
    await page.goto(pathToFileURL(path.resolve(file)).href);
    const value = async()=>JSON.parse(await page.textContent("#json"));
    const save = page.locator("#save");
    const imported = async data => page.setInputFiles("#file",{name:"x.json",mimeType:"application/json",buffer:Buffer.from(data)});
    assert(await page.isHidden("#file"));
    assert(await save.isEnabled());
    await page.screenshot({path:path.join(scratch,"desktop.png"),fullPage:true});
    await page.selectOption("#preset","library");
    assert.equal((await value()).predictors.ms2.model,"altimeter");
    await page.click("[data-page=runtime]");
    const batch = page.locator('[id="runtime.batch_size"]');
    assert.equal(await batch.inputValue(),"");
    await batch.fill("128");
    assert.equal((await value()).runtime.batch_size,128);
    await batch.fill("");
    assert.equal((await value()).runtime.batch_size,null);
    assert(await save.isEnabled());
    const engine = name=>page.locator('[aria-label="library.prepare_for"] button').getByText(name);
    await engine("pioneer").click();
    await engine("mumdia").click();
    assert.deepEqual((await value()).library.prepare_for,["pioneer","mumdia"]);
    await page.selectOption('[id="library.fast"]',"fast");
    assert(await save.isDisabled());
    await engine("Requested format").click();
    assert(await save.isEnabled());
    assert.equal((await value()).library.fast,true);
    await page.click("[data-page=models]");
    for (const preset of ["orbitrap","astral","timstof","default"]) {
      await page.selectOption("#preset",preset);
      assert(await save.isEnabled());
      fs.writeFileSync(path.join(scratch,preset+".json"),await page.textContent("#json"));
    }
    for(const id of ["rt","ms2","im"]) {
      const locator = "#model-"+id;
      const names=await page.locator(locator+" option").evaluateAll(options=>options.map(x=>x.value));
      for(const name of names) {
        await page.selectOption(locator,name);
        assert(await save.isEnabled(),name);
      }
      await page.selectOption("#preset","orbitrap");
      await page.selectOption("#preset","default");
    }
    await page.selectOption("#model-ms2","prosit-2020-hcd");
    assert((await page.textContent("#form")).includes("20, 28, 34, 41"));
    await page.selectOption("#model-ms2","unispec");
    assert((await page.textContent("#form")).includes("Four points missed"));
    await page.selectOption('[id="collision_energy.mode"]',"spline");
    await page.fill('[id="collision_energy.grid"]',"20, 29, 26, 40");
    assert(await save.isDisabled());
    await page.fill('[id="collision_energy.grid"]',"20, 24, 30, 35, 41");
    assert(await save.isEnabled());
    assert.deepEqual((await value()).collision_energy.grid,[20,24,30,35,41]);
    await page.selectOption('[id="collision_energy.mode"]',"fixed");
    assert.equal((await value()).collision_energy.grid,null);
    assert(await page.locator('[id="instrument.name"] option[value=Astral]').isDisabled());
    await page.click("[data-page=selection]");
    await page.fill('[id="peptides.min_mass_da"]',"900");
    await page.fill('[id="peptides.max_mass_da"]',"850");
    assert(await save.isDisabled());
    await page.fill('[id="peptides.max_mass_da"]',"4000");
    await page.getByRole("button",{name:"3",exact:true}).click();
    await page.click("[data-page=fragments]");
    await page.getByRole("button",{name:"Intact only"}).click();
    await page.getByRole("button",{name:"y",exact:true}).click();
    await page.fill('[id="fragments.top_n"]',"8");
    await page.click("[data-page=runtime]");
    await page.fill('[id="output.directory"]',"local & <offline>");
    const expected=await value();
    assert.deepEqual(expected.precursors.charges,[3]);
    assert.deepEqual(expected.fragments.neutral_losses,[]);
    assert.deepEqual(expected.fragments.ion_types,["y"]);
    assert.equal(expected.fragments.top_n,8);
    assert.equal(expected.output.directory,"local & <offline>");
    assert(await save.isEnabled());
    const event=page.waitForEvent("download");
    await save.click();
    const downloaded=await event;
    const dest=path.join(scratch,downloaded.suggestedFilename());
    await downloaded.saveAs(dest);
    assert.deepEqual(JSON.parse(fs.readFileSync(dest)),expected);
    await page.selectOption("#preset","timstof");
    await page.setInputFiles("#file",dest);
    await page.waitForFunction(()=>document.querySelector("#model-ms2")?.value==="unispec");
    assert.deepEqual(await value(),expected);
    for(const text of ['{"alien":true}', '{', '{"schema_version":2}', '{"predictors":{"ms2":{"model":"unknown"}}}', '{"runtime":{"threads":2,"threads":3}}']){
      await page.evaluate(()=>document.querySelector("#notice").hidden=true);
      await imported(text);
      await page.locator("#notice").waitFor({state:"visible"});
      assert.deepEqual(await value(),expected);
    }
    await imported('{"predictors":{"rt":{"model":"deeplc"}}}');
    await page.locator("#notice").waitFor({state:"hidden"});
    assert.equal((await value()).predictors.ms2,null);
    await page.selectOption("#preset","astral");
    await page.setViewportSize({width:390,height:844});
    for (const tab of ["models","selection","fragments","runtime"]) {
      await page.click("[data-page="+tab+"]");
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),tab);
      await page.screenshot({path:path.join(scratch,tab+".png"),fullPage:true});
    }
    assert.deepEqual(issues,[]);
    console.log("Passed offline controls, validation, presets, all model menus, JSON round trip, four mobile layouts and zero remote requests.");
  } finally {await browser.close();}
}
test(...process.argv.slice(2)).catch(error=>{console.error(error);process.exitCode=1});
