"use strict";
const $ = id => document.getElementById(id);
const {schema, defaults, presets, inventory, grid:defaultGrid} = JSON.parse($("data").textContent);
const titles = {rt:"Retention time", ms2:"Fragment spectra", im:"Ion mobility"};
const labels = {
  min_length:"Min length (aa)", max_length:"Max length (aa)", min_mass_da:"Min neutral mass (Da)",
  max_mass_da:"Max neutral mass (Da)", min_mz:"Min m/z", max_mz:"Max m/z", name:"Instrument",
  nce:"NCE (%)", calibration:"DeepLC calibration Parquet", top_n:"Top N", min_fragments:"Min fragments",
  directory:"Output directory", min_relative_intensity:"Min relative intensity", sort_by_length:"Sort by length"
};
let state = structuredClone(defaults), page = "models";
const base = s => s.$ref ? schema.$defs[s.$ref.split("/").pop()] : s.anyOf ? base(s.anyOf[0]) : s;
const spec = path => path.split(".").reduce((s,k) => base(s).properties[k], schema);
const lookup = path => path.split(".").reduce((s,k) => s?.[k], state);
const model = task => state.predictors[task]?.model;
const limits = task => inventory[model(task)]?.tasks[task];
function el(tag, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}
function put(path, value, redraw=false) {
  const parts = path.split("."), key = parts.pop();
  parts.reduce((s,k) => s[k],state)[key] = value;
  $("preset").value = "custom";
  $("notice").hidden = true;
  if (redraw) render();
  else preview();
}
function select(values, current, onChange) {
  const s = el("select");
  values.forEach(([value,label]) => s.add(new Option(label,value)));
  s.value = current;
  s.onchange = () => onChange(s.value);
  return s;
}
function field(path, disabled=false) {
  const key = path.split(".").pop(), def = spec(path), type = base(def);
  const label = el("label",labels[key] || def.title,"field");
  const current = lookup(path);
  let input;
  if (type.enum) {
    input = select(type.enum.map(k => [k,k]),current,v => {
      if (path==="collision_energy.mode") {
        state.instrument.nce=state.collision_energy.reference_nce ?? state.collision_energy.nce ?? state.instrument.nce;
        state.collision_energy=structuredClone(defaults.collision_energy);
      }
      put(path,v,true);
    });
    const allowed = key === "name" ? limits("ms2")?.instruments : key === "fragmentation" ? limits("ms2")?.methods : null;
    if (allowed) for (const option of input.options) option.disabled = !allowed.includes(option.value);
  } else if (key==="grid") {
    input=el("input");
    input.type="text";
    input.placeholder=(inventory[model("ms2")].sampling?.grid || defaultGrid).join(", ");
    input.value=current?.join(", ") ?? "";
    input.oninput=()=>put(path,input.value.trim() ? input.value.split(",").map(Number) : null);
  } else {
    input = el("input");
    input.type = type.type === "string" ? "text" : "number";
    if (input.type === "number") {
      input.step = type.type === "integer" ? "1" : "any";
      if (type.minimum !== undefined) input.min = type.minimum;
      if (type.maximum !== undefined) input.max = type.maximum;
    }
    input.placeholder = key === "calibration" ? "Optional local path" : "Auto";
    input.value = current ?? "";
    input.oninput = () => put(path, input.validity.badInput ? NaN : input.value === "" ? null :
      input.type === "number" ? input.valueAsNumber : input.value);
  }
  input.id = path;
  input.disabled = disabled || Object.hasOwn(type,"const");
  if (def.description) label.title = def.description;
  label.append(input);
  return label;
}
function choices(path, values, allowed=values) {
  const wrapper = el("div",spec(path).title,"field wide");
  wrapper.title = spec(path).description || "";
  const group = el("div",undefined,"chips"), current = lookup(path);
  group.setAttribute("role","group");
  group.setAttribute("aria-label",path);
  function chip(text, active, value, disabled=false) {
    const b = el("button",text);
    b.disabled = disabled;
    b.setAttribute("aria-pressed",active);
    b.onclick = () => put(path,value,true);
    group.append(b);
  }
  const engines = path === "library.prepare_for";
  if (engines) chip("Requested format",!current.length,[]);
  else chip("All",current === null,null);
  const losses = path.endsWith("neutral_losses");
  if (losses) chip("Intact only",current?.length === 0,[]);
  for (const v of new Set([...values, ...(current || [])])) {
    const active = current?.includes(v) || false;
    const next = active ? current.filter(k => k !== v) : [...(current || []),v];
    chip(v,active,next.length || losses || engines ? next : null,!active && !allowed.includes(v));
  }
  wrapper.append(group);
  return wrapper;
}
function models(form) {
  form.append(el("h2","Predictors"),el("p","Select a local model for each property or switch a task off."));
  const list = el("div",undefined,"models");
  for (const [task,title] of Object.entries(titles)) {
    const name = model(task), info = inventory[name], cap = limits(task);
    const row = el("div",undefined,"model"), label = el("label",title);
    label.htmlFor = "model-" + task;
    label.append(el("small",cap ? cap.length.join("–")+" residues" : "Disabled"));
    const options = spec("predictors."+task+".model").enum.map(k=>[k,k]);
    const input = select([["","Off"],...options],name || "",v => {
      if (!v && task === "ms2") {
        state.fragments = structuredClone(defaults.fragments);
        state.collision_energy = structuredClone(defaults.collision_energy);
      }
      put("predictors."+task,v ? (task === "rt" ? {model:v,calibration:null} : {model:v}) : null,true);
    });
    input.id = label.htmlFor;
    row.append(label,input,el("span",name ? info.present ? "Local" : "Missing" : "Off",
      "tag " + (!name ? "disabled" : info.present ? "" : "missing")));
    list.append(row);
  }
  form.append(list);
  const detail = el("details");
  detail.append(el("summary","Supported modifications · UniMod IDs"));
  for (const task of Object.keys(titles)) {
    if (model(task)) detail.append(el("p",titles[task]+" · "+inventory[model(task)].mods));
  }
  form.append(detail);
  if (model("ms2")) {
    form.append(el("h2","Instrument"),el("p","Input columns override these defaults."));
    const grid = el("div",undefined,"grid three"), cap = limits("ms2");
    const e=state.collision_energy;
    const energyPath=e.reference_nce!==null ? "collision_energy.reference_nce" : e.nce!==null ? "collision_energy.nce" : "instrument.nce";
    grid.append(field("instrument.name"),field("instrument.fragmentation",cap.methods.length===1 && cap.methods.includes(state.instrument.fragmentation)),
                field(energyPath,!cap.nce));
    form.append(grid,el("p",cap.nce ? "NCE must be above "+cap.nce[0]+" and below "+cap.nce[1]+"%." : "This model uses a fixed energy.","help"));
    const curves=el("div",undefined,"grid");
    curves.append(field("collision_energy.mode",!cap.nce && e.mode==="auto"));
    if (e.mode==="spline" && cap.nce) {
      curves.append(field("collision_energy.ranking"));
      const points=field("collision_energy.grid");
      points.classList.add("wide");
      curves.append(points);
    }
    const sampling=inventory[model("ms2")].sampling;
    const message=!cap.nce ? "Always stores one intensity." :
      e.mode==="fixed" || state.library.fast ? "Single-energy library. No curve fit." :
      !sampling ? "Altimeter supplies native curves. The grid controls area ranking." :
      "Default fit grid · "+sampling.grid.join(", ")+". "+
      (e.mode==="spline" ? "Enter comma-separated energies to override. " : "")+
      (sampling.four_point_passed ? "" : "Four points missed the held-out accuracy thresholds. ")+
      "Eight energies require an explicit grid.";
    form.append(el("h2","Collision energy"),curves,el("p",message,"help"));
  }
  if (model("rt")==="deeplc") {
    const grid = el("div",undefined,"grid");
    const calibration = field("predictors.rt.calibration");
    calibration.classList.add("wide");
    grid.append(calibration);
    form.append(grid);
  }
}
function precursorCharges() {
  return [1,2,3,4,5,6,7,8].filter(z => ["ms2","im"].every(task => {
    const c = limits(task);
    return !c || (c.byInstrument?.[state.instrument.name.toUpperCase()] || c.charges).includes(z);
  }));
}
function render() {
  const form = $("form");
  form.replaceChildren();
  for (const tab of document.querySelectorAll("nav button")) {
    tab.setAttribute("aria-current",page===tab.dataset.page);
    tab.onclick = () => { page = tab.dataset.page; render(); };
  }
  function section(heading, description, fields) {
    const grid = el("div",undefined,"grid");
    grid.append(...fields);
    form.append(el("h2",heading),el("p",description),grid);
  }
  const fields = (prefix,keys) => keys.map(k=>field(prefix+"."+k));
  if (page==="models") models(form);
  if (page==="selection") {
    section("Peptides","Mass includes modifications. Blank limits leave the input unrestricted.",
      fields("peptides",Object.keys(base(spec("peptides")).properties)));
    section("Precursors","Filter existing charge states. Both m/z bounds are inclusive.",
      [...fields("precursors",["min_mz","max_mz"]),choices("precursors.charges",[1,2,3,4,5,6,7,8],precursorCharges())]);
  }
  if (page==="fragments") {
    const c = limits("ms2");
    if (!c) form.append(el("h2","Fragments"),el("p","Select a fragment model on the Models tab to enable these settings."));
    else {
      section("Fragment eligibility","Filter ions before ranking peaks within each precursor.",[
        ...fields("fragments",["min_mz","max_mz"]),
        choices("fragments.ion_types",base(spec("fragments.ion_types")).items.enum,c.ions),
        choices("fragments.charges",[1,2,3,4,5,6,7].slice(0,c.max_z)),
        choices("fragments.neutral_losses",base(spec("fragments.neutral_losses")).items.enum,c.losses)]);
      section("Peak selection","Relative intensity is a fraction from 0 to 1. Minimum count applies to all outputs.",
        fields("fragments",["normalization","min_relative_intensity","min_fragments","top_n"]));
    }
  }
  if (page==="runtime") {
    section("Local CPU","Leave batch size blank for model-specific library batches or 128 for standalone prediction.",
      fields("runtime",["threads","batch_size","sort_by_length","device","offline"]));
    const mode=select([["regular","Keep reusable library"],["fast","Fast · engine output only"]],
      state.library.fast ? "fast" : "regular",v=>put("library.fast",v==="fast",true));
    mode.id="library.fast";
    const label=el("label","Build mode","field wide");
    label.append(mode);
    section("FASTA library","Only for the library command. Prepare decoys for additional outputs before export. Fast uses one energy and one output.",
      [label,choices("library.prepare_for",["diann","mumdia","pioneer"])]);
    section("Output","Use a new directory. Existing results are never overwritten.",
      fields("output",["directory","format"]));
  }
  preview();
}
// Resolve defaults and check JSON types recursively, including nested optional tasks.
function resolve(value, def=schema, path="config") {
  const type = base(def);
  const fail = msg => { throw new Error(path+" · "+msg); };
  if (value === undefined) {
    if (Object.hasOwn(def,"default")) value = structuredClone(def.default);
    else if (type.type === "object") value = {};
    else fail("Required");
  }
  if (value === null && def.anyOf?.some(v=>v.type==="null")) return null;
  if (value === null || (type.type==="object" ? typeof value !== "object" || Array.isArray(value) :
      type.type==="integer" ? !Number.isSafeInteger(value) : type.type==="array" ?
      !Array.isArray(value) : typeof value !== type.type)) fail("Expected "+type.type);
  if (type.type==="object") {
    for (const k of Object.keys(value)) if (!Object.hasOwn(type.properties,k)) fail("Unknown key "+k);
    return Object.fromEntries(Object.entries(type.properties).map(([k,s])=>[k,resolve(value[k],s,path+"."+k)]));
  }
  if (type.type==="array") {
    if (value.length < type.minItems || new Set(value).size !== value.length) fail("Invalid selection");
    return value.map(v=>resolve(v,type.items,path));
  }
  if (typeof value==="number" && (!Number.isFinite(value) || value < type.minimum || value > type.maximum ||
      value <= type.exclusiveMinimum || value >= type.exclusiveMaximum)) fail("Outside allowed range");
  if (typeof value==="string" && !value.trim()) fail("Cannot be blank");
  if (type.enum && !type.enum.includes(value) || Object.hasOwn(type,"const") && value!==type.const) fail("Unsupported value");
  return value;
}
function check() {
  resolve(state);
  const {peptides:p,precursors:w,fragments:f,instrument:i} = state;
  for (const [k,o] of Object.entries({peptides:p,precursors:w,fragments:f})) {
    for (const field of ["length","mass_da","mz"]) {
      const a=o["min_"+field], b=o["max_"+field];
      if (a && b && a>b) throw new Error(k+" · Minimum cannot exceed maximum");
    }
  }
  const enabled = Object.keys(titles).filter(t=>model(t));
  if (!enabled.length) throw new Error("Enable at least one predictor");
  if (model("rt")!=="deeplc" && state.predictors.rt?.calibration) throw new Error("Calibration requires DeepLC");
  for (const task of enabled) {
    const [low,high] = limits(task).length;
    if ([p.min_length,p.max_length].some(n=>n && (n<low || n>high))) throw new Error(model(task)+" requires "+low+"–"+high+" residues");
  }
  const c=limits("ms2");
  const e=state.collision_energy, ref=e.reference_nce ?? e.nce ?? i.nce;
  if (state.library.fast && (e.grid || state.library.prepare_for.length>1)) throw new Error("Fast needs a single output without a fit grid");
  if (e.mode!=="spline" && (e.grid || e.reference_nce!==null)) throw new Error("Grid and reference require spline mode");
  if (e.mode!=="fixed" && e.nce!==null) throw new Error("Explicit collision_energy.nce requires fixed mode");
  if (!c && JSON.stringify(e)!==JSON.stringify(defaults.collision_energy)) throw new Error("Collision energy requires MS2");
  if (e.mode==="spline") {
    const points=e.grid || inventory[model("ms2")].sampling?.grid || defaultGrid;
    if (points.some((v,k)=>k>0 && v<=points[k-1])) throw new Error("Grid must be strictly increasing");
    if (c?.nce && (points[0]<=c.nce[0] || points.at(-1)>=c.nce[1] || ref<points[0] || ref>points.at(-1))) throw new Error("Check grid range and reference NCE");
  }
  if (c) {
    if (c.instruments && !c.instruments.includes(i.name)) throw new Error("Choose a compatible instrument for "+model("ms2"));
    if (!c.methods.includes(i.fragmentation)) throw new Error("Choose a compatible fragmentation method");
    if (c.nce && !(ref>c.nce[0] && ref<c.nce[1])) throw new Error("NCE outside the model range");
    if (f.ion_types?.some(x=>!c.ions.includes(x)) || f.charges?.some(x=>x>c.max_z) || f.neutral_losses?.some(x=>!c.losses.includes(x))) throw new Error("Review unsupported ion, charge or loss selections in Fragments");
    if (f.top_n && f.min_fragments>f.top_n) throw new Error("Top N must cover the minimum fragment count");
  } else if (Object.keys(f).some(k=>f[k]!==defaults.fragments[k])) throw new Error("Fragment settings require an MS2 model");
  if (w.charges?.some(z=>!precursorCharges().includes(z))) throw new Error("Unsupported precursor charge for the selected models");
  const absent = enabled.filter(t=>!inventory[model(t)].present);
  return absent.length ? "Weights missing locally for "+absent.map(model).join(", ")+". Export is available." : "";
}
function preview() {
  const pre=$("json"), position=pre.scrollTop;
  const text=JSON.stringify(state,null,2);
  pre.replaceChildren();
  for (const token of text.split(/("(?:[^"\\]|\\.)*":?|\b(?:true|false|null|-?\d+(?:\.\d+)?)\b)/g)) {
    if (token.startsWith('"')) pre.append(el("span",token,token.endsWith(":")?"key":"str"));
    else pre.append(el("span",token,"value"));
  }
  pre.scrollTop=position;
  try {
    const warning=check();
    $("status").textContent=warning || "✓   Settings valid  ·  Ready to export";
    $("status").className=warning?"problem":"";
    $("save").disabled=$("copy").disabled=false;
  } catch (error) {
    $("status").className="problem";
    $("status").textContent=error.message;
    $("save").disabled=$("copy").disabled=true;
  }
}
$("preset").onchange=e=>{
  state=structuredClone(presets[e.target.value] || defaults);
  $("notice").hidden=true;
  render();
};
$("load").onclick=()=>$("file").click();
function parseSettings(text) {
  const parsed = JSON.parse(text);
  // JSON.parse keeps only the last duplicate. Match the CLI before replacing state.
  const stack = [];
  for (const [token,key] of text.matchAll(/("(?:[^"\\]|\\.)*")\s*:?|[{}]/g)) {
    if (token === "{") stack.push(new Set());
    else if (token === "}") stack.pop();
    else if (token.endsWith(":")) {
      const field = JSON.parse(key), keys = stack.at(-1);
      if (keys.has(field)) throw new Error("Duplicate JSON key "+field);
      keys.add(field);
    }
  }
  return resolve(parsed);
}
$("file").onchange=async e=>{
  const file=e.target.files[0];
  if (!file) return;
  try {
    const next=parseSettings(await file.text());
    state=next;
    $("preset").value="custom";
    $("notice").hidden=true;
    page="models";
    render();
  } catch (error) {
    $("notice").hidden=false;
    $("notice").textContent="Could not load settings. "+error.message;
  } finally { e.target.value=""; }
};
$("save").onclick=()=>{
  const a=el("a");
  a.href=URL.createObjectURL(new Blob([$("json").textContent+"\n"],{type:"application/json"}));
  a.download="config.json";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$("copy").onclick=async ()=>{
  try {
    await navigator.clipboard.writeText($("json").textContent);
    $("copy").textContent="Copied";
    setTimeout(()=>$("copy").textContent="Copy",1500);
  } catch {
    const range=document.createRange();
    range.selectNodeContents($("json"));
    const selection=window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    $("copy").textContent="Press ⌘/Ctrl+C";
  }
};
render();
