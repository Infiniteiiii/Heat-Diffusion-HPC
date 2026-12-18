"use strict";

const $ = id => document.getElementById(id);
const form = $("config");
const thermal = $("thermal");
const history = $("history");
const state = { result: null, config: null, frame: 0, view: "map", probe: null, timer: null, bounds: null };
const palette = [[20,40,93],[35,107,181],[24,166,157],[233,205,76],[240,123,50],[189,38,61],[255,242,206]];
const decimal = (value, digits=2) => Number(value).toFixed(digits);

function color(value, {scaleMin, scaleMax} = state.result) {
  const position = Math.max(0, Math.min(1, (value-scaleMin)/Math.max(scaleMax-scaleMin, 1e-9))) * (palette.length-1);
  const i = Math.min(palette.length-2, Math.floor(position));
  return palette[i].map((channel,j) => Math.round(channel+(palette[i+1][j]-channel)*(position-i)));
}

function rgb(value) { return `rgb(${color(value).join(",")})`; }
function write(id, value) { $(id).textContent = value; }

function readConfig() {
  return Object.fromEntries([...new FormData(form)].map(([key,value]) => [key, key === "material" ? value : Number(value)]));
}

function fillTrack(slider) {
  const span = slider.max - slider.min;
  const percent = span ? 100 * (slider.value - slider.min) / span : 0;
  slider.style.setProperty("--fill", percent + "%");
}

function updateSliders() {
  form.querySelectorAll('input[type="range"]').forEach(fillTrack);
  const c = readConfig();
  write("power-value", `${c.power} W`);
  for (const key of ["sourceX", "sourceY", "sourceSize"]) write(`${key}-value`, `${Math.round(c[key]*100)}%`);
}

function plotMap(frame) {
  const ctx = thermal.getContext("2d"), {rows,columns} = state.result, c = state.config;
  const w = thermal.width, h = thermal.height;
  ctx.clearRect(0,0,w,h);
  const scale = Math.min((w-120)/c.width,(h-65)/c.height);
  const width = c.width*scale, height = c.height*scale;
  const x = (w-width)/2, y = (h-height)/2-7;
  state.bounds = {x,y,width,height};
  const raster = document.createElement("canvas");
  raster.width = columns; raster.height = rows;
  const pixels = raster.getContext("2d").createImageData(columns,rows);
  frame.field.forEach((value,i) => pixels.data.set([...color(value),255], i*4));
  raster.getContext("2d").putImageData(pixels,0,0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(raster,x,y,width,height);
  ctx.strokeStyle = "#a8c3e5"; ctx.lineWidth = 1.5; ctx.strokeRect(x,y,width,height);
  ctx.strokeStyle = "rgba(255,255,255,.85)"; ctx.setLineDash([6,5]);
  ctx.strokeRect(x+(c.sourceX-c.sourceSize/2)*width,y+(c.sourceY-c.sourceSize/2)*height,c.sourceSize*width,c.sourceSize*height);
  ctx.setLineDash([]);
  ctx.fillStyle = "#9eb2ce"; ctx.font = "15px Segoe UI"; ctx.textAlign="center";
  ctx.fillText(`${c.width} mm`,x+width/2,y+height+25);
  ctx.save(); ctx.translate(x-23,y+height/2); ctx.rotate(-Math.PI/2); ctx.fillText(`${c.height} mm`,0,0); ctx.restore();
  if (state.probe) {
    const px=x+state.probe.x/(columns-1)*width, py=y+state.probe.y/(rows-1)*height;
    ctx.strokeStyle="#fff"; ctx.lineWidth=2; ctx.beginPath(); ctx.arc(px,py,7,0,Math.PI*2); ctx.stroke();
    ctx.strokeStyle="#0b1322"; ctx.beginPath(); ctx.arc(px,py,4,0,Math.PI*2); ctx.stroke();
  }
}

const camera = { yaw: Math.PI / 4, pitch: 0.52 };
let drag = null;
let redraw = null;

function rotate(yaw, pitch) {
  camera.yaw = yaw;
  camera.pitch = Math.max(0.12, Math.min(1.52, pitch));
  if (redraw !== null) return;
  redraw = requestAnimationFrame(() => {
    redraw = null;
    if (state.view === "surface" && state.result) {
      plotSurface(state.result.frames[state.frame]);
    }
  });
}

function resetCamera() {
  rotate(Math.PI / 4, 0.52);
}

thermal.addEventListener("pointerdown", event => {
  if (state.view !== "surface" || drag || event.button !== 0) return;
  thermal.setPointerCapture(event.pointerId);
  drag = { id: event.pointerId, x: event.clientX, y: event.clientY, ...camera };
  thermal.classList.add("dragging");
});

thermal.addEventListener("pointermove", event => {
  if (drag?.id !== event.pointerId) return;
  const dx = (event.clientX - drag.x) / thermal.clientWidth;
  const dy = (event.clientY - drag.y) / thermal.clientHeight;
  rotate(drag.yaw + dx * Math.PI * 2, drag.pitch + dy * 2);
});

thermal.addEventListener("lostpointercapture", event => {
  if (drag?.id === event.pointerId) {
    drag = null;
    thermal.classList.remove("dragging");
  }
});

thermal.addEventListener("keydown", event => {
  if (state.view !== "surface") return;
  const keys = { ArrowLeft: [-1,0], ArrowRight: [1,0], ArrowUp: [0,1], ArrowDown: [0,-1] };
  if (event.key === "Home") resetCamera();
  else if (keys[event.key]) {
    const [x,y] = keys[event.key];
    rotate(camera.yaw + x * 0.12, camera.pitch + y * 0.08);
  } else return;
  event.preventDefault();
});

$("reset-view").addEventListener("click", resetCamera);

function plotSurface(frame) {
  const ctx = thermal.getContext("2d");
  const { rows, columns, scaleMin, scaleMax } = state.result;
  const { width, height } = state.config;
  const cos = Math.cos(camera.yaw), sin = Math.sin(camera.yaw);
  const tilt = Math.sin(camera.pitch), lift = Math.cos(camera.pitch);
  const range = Math.max(scaleMax - scaleMin, 1e-9);
  const diagonal = Math.hypot(width, height);
  const scale = Math.min(775 / diagonal, 425 / (diagonal * (tilt + 0.48 * lift)));
  const amplitude = diagonal * scale * 0.48 * lift;
  ctx.clearRect(0, 0, thermal.width, thermal.height);
  state.bounds = null;

  const points = frame.field.map((temperature, index) => {
    const x = (index % columns / (columns - 1) - 0.5) * width * scale;
    const y = (Math.floor(index / columns) / (rows - 1) - 0.5) * height * scale;
    const depth = x * sin + y * cos;
    return [450 + x * cos - y * sin,
            250 + depth * tilt + amplitude * (0.5 - (temperature - scaleMin) / range)];
  });

  // Walk each axis from the far edge towards the viewer in every quadrant.
  for (let row = 0; row < rows - 1; row++) {
    const y = cos >= 0 ? row : rows - 2 - row;
    for (let col = 0; col < columns - 1; col++) {
      const x = sin >= 0 ? col : columns - 2 - col;
      const i = y * columns + x;
      const j = i + columns;
      const field = frame.field;
      ctx.beginPath();
      ctx.moveTo(...points[i]);
      ctx.lineTo(...points[i+1]);
      ctx.lineTo(...points[j+1]);
      ctx.lineTo(...points[j]);
      ctx.closePath();
      ctx.fillStyle = rgb((field[i] + field[i+1] + field[j] + field[j+1]) / 4);
      ctx.fill();
      ctx.strokeStyle = "rgba(9,17,34,.28)";
      ctx.lineWidth = 0.7;
      ctx.stroke();
    }
  }
  ctx.font = "15px Segoe UI";
  ctx.fillStyle = "#b8c9df";
  const angle = (Math.round(camera.yaw * 180 / Math.PI) % 360 + 360) % 360;
  ctx.fillText("Orbit " + angle + "\u00b0   Tilt " + Math.round(camera.pitch * 180 / Math.PI) + "\u00b0", 14, 24);
}

function plotHistory() {
  const ctx=history.getContext("2d"), {frames,scaleMin,scaleMax,columns}=state.result;
  const w=history.width,h=history.height,left=60,right=w-18,top=14,bottom=h-32;
  const range=Math.max(scaleMax-scaleMin,1,...frames.map(f=>f.prediction-scaleMin)), duration=frames.at(-1).time;
  const xp=t=>left+t/duration*(right-left),yp=v=>bottom-(v-scaleMin)/range*(bottom-top);
  ctx.clearRect(0,0,w,h);ctx.font="13px Segoe UI";ctx.fillStyle="#91a3bd";ctx.strokeStyle="#2d4057";ctx.lineWidth=1;
  for(let i=0;i<=4;i++){const v=scaleMin+range*i/4,y=yp(v);ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();ctx.textAlign="right";ctx.fillText(`${decimal(v,1)}°`,left-8,y+4);}
  for(let i=0;i<=5;i++){const t=duration*i/5;ctx.textAlign="center";ctx.fillText(`${decimal(t,1)} s`,xp(t),h-9);}
  function series(get,color){ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.beginPath();frames.forEach((f,i)=>{const x=xp(f.time),y=yp(get(f));i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();}
  series(f=>f.peak,"#ffb05b");series(f=>f.mean,"#8cb8ff");
  if(state.probe)series(f=>f.field[state.probe.y*columns+state.probe.x],"#52d9ca");
  ctx.setLineDash([8, 5]);
  series(f => f.prediction, "#d5a5ff");
  ctx.setLineDash([]);
  ctx.strokeStyle="#dce6f5";ctx.setLineDash([4,5]);ctx.beginPath();ctx.moveTo(xp(frames[state.frame].time),top);ctx.lineTo(xp(frames[state.frame].time),bottom);ctx.stroke();ctx.setLineDash([]);
}

function render() {
  if(!state.result)return;
  const r=state.result,c=state.config,frame=r.frames[state.frame];
  write("ml-peak", decimal(frame.prediction) + " °C");
  write("ml-error", decimal(Math.abs(frame.peak - frame.prediction), 3) + " K");
  write("ml-domain", frame.outsideDomain.length
    ? "Outside training range (" + frame.outsideDomain.join(", ") + ")"
    : "Within input ranges");
  $("ml-domain").classList.toggle("warning", frame.outsideDomain.length > 0);
  write("peak",`${decimal(frame.peak,1)} °C`);write("mean",`${decimal(frame.mean,1)} °C`);
  write("elapsed",`${decimal(frame.time)} s`);write("runtime",`${decimal(r.solverSeconds*1000,0)} ms`);
  write("timeline-time",`${decimal(frame.time)} s`);$("timeline").value=state.frame;fillTrack($("timeline"));
  write("scale-max",decimal(r.scaleMax,1));write("scale-min",decimal(r.scaleMin,1));
  write("geometry",`${r.columns} × ${r.rows} nodes · ${c.width} × ${c.height} mm`);
  if(state.probe){const p=state.probe;write("probe",`Probe (${decimal(p.x*c.width/(r.columns-1),1)}, ${decimal(p.y*c.height/(r.rows-1),1)} mm): ${decimal(frame.field[p.y*r.columns+p.x],2)} °C`);}else write("probe","Probe —");
  write("backend", {browser: "Browser CPU", numpy: "NumPy CPU", python: "Python CPU"}[r.backend]);
  write("steps",r.steps.toLocaleString());write("dt",r.dt.toPrecision(4));write("diffusivity",r.diffusivity.toExponential(3));write("conductivity",r.conductivity);
  state.view==="map"?plotMap(frame):plotSurface(frame);
  plotHistory();
}

function stop(){clearInterval(state.timer);state.timer=null;$("play").textContent="▶";$("play").setAttribute("aria-label","Play animation");}
function play(){
  if(!state.result)return;
  if(state.timer){stop();return;}
  if(state.frame===state.result.frames.length-1)state.frame=0;
  $("play").textContent="Ⅱ";$("play").setAttribute("aria-label","Pause animation");render();
  state.timer=setInterval(()=>{if(state.frame>=state.result.frames.length-1){stop();return;}state.frame++;render();},100);
}

async function run(event){
  event?.preventDefault();stop();const config=readConfig();const button=$("run");
  button.disabled=true;button.textContent="Simulating…";$("error").hidden=true;
  write("connection","Computing temperature field");$("connection").classList.remove("ready");
  try{
    let result;
    if (typeof thermalBundle !== "undefined") {
      result = portableSimulation(config, thermalBundle);
    } else {
      const response = await fetch("/api/simulate", {
        method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(config)
      });
      result = await response.json();
      if (!response.ok) throw new Error(result.error || "Simulation failed.");
    }
    state.config=config;state.result=result;showFieldComparison(result);state.frame=result.frames.length-1;
    write("ml-time", decimal(result.inferenceSeconds * 1000, 2) + " ms");
    write("ml-count", result.frames.length + " peak estimates");
    for (const row of document.querySelectorAll("[data-model]")) {
      const model = row.dataset.model;
      const scores = result.report.scores;
      row.cells[1].textContent = decimal(scores.test[model].mae, 3);
      row.cells[2].textContent = decimal(scores.test[model].p95, 3);
      row.cells[3].textContent = decimal(scores.wide[model].mae, 3);
    }
    state.probe={x:Math.round(config.sourceX*(result.columns-1)),y:Math.round(config.sourceY*(result.rows-1))};
    $("timeline").max=result.frames.length-1;render();write("connection","Solver ready");$("connection").classList.add("ready");
  }catch(error){write("error",error.message);$("error").hidden=false;write("connection","Simulation unavailable");}
  finally{button.disabled=false;button.innerHTML="Run simulation <span>→</span>";}
}

function setView(view) {
  state.view = view;
  const surface = view === "surface";
  thermal.classList.toggle("orbit", surface);
  thermal.tabIndex = surface ? 0 : -1;
  $("reset-view").hidden = !surface;
  write("view-hint", surface ? "Drag or use arrow keys to rotate. Home resets the view."
                             : "Click the map to set a temperature probe.");
  for (const mode of ["map", "surface"]) {
    const button = $("view-" + mode);
    button.classList.toggle("selected", mode === view);
    button.setAttribute("aria-pressed", String(mode === view));
  }
  render();
}
thermal.addEventListener("click",event=>{
  if(!state.bounds||!state.result)return;
  const rect=thermal.getBoundingClientRect(),b=state.bounds;
  const x=((event.clientX-rect.left)*thermal.width/rect.width-b.x)/b.width,y=((event.clientY-rect.top)*thermal.height/rect.height-b.y)/b.height;
  if(x<0||x>1||y<0||y>1)return;
  state.probe={x:Math.round(x*(state.result.columns-1)),y:Math.round(y*(state.result.rows-1))};render();
});
form.addEventListener("input",updateSliders);form.addEventListener("submit",run);
$("play").addEventListener("click",play);$("restart").addEventListener("click",()=>{stop();state.frame=0;render();});
$("timeline").addEventListener("input",event=>{stop();state.frame=Number(event.target.value);render();});
$("view-map").addEventListener("click",()=>setView("map"));$("view-surface").addEventListener("click",()=>setView("surface"));
function plotScaling() {
  const chart = $("scaling");
  const ctx = chart.getContext("2d");
  const records = Array.from($("gpu-results").tBodies[0].rows, row =>
    Array.from(row.cells, cell => parseFloat(cell.textContent)));
  const x = nodes => 100 + (nodes - 21) * 3.4;
  const y = ms => 220 - Math.log10(ms) * 53;
  ctx.font = "16px Segoe UI";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#b7c6d9";
  ctx.textAlign = "right";
  for (const ms of [1, 10, 100, 1000]) {
    ctx.strokeStyle = "#304359";
    ctx.beginPath();
    ctx.moveTo(85, y(ms));
    ctx.lineTo(864, y(ms));
    ctx.stroke();
    ctx.fillText(ms + " ms", 77, y(ms) + 5);
  }
  ctx.textAlign = "center";
  for (const [nodes] of records) ctx.fillText(nodes, x(nodes), 258);
  ctx.fillText("Nodes per side", 470, 277);
  for (const [column, label, color] of [[1, "NumPy", "#8cb8ff"], [2, "CUDA", "#52d9ca"]]) {
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.fillText(label, 40 + column * 95, 28);
    ctx.lineWidth = 3;
    ctx.beginPath();
    for (const record of records) ctx.lineTo(x(record[0]), y(record[column]));
    ctx.stroke();
    for (const record of records) {
      ctx.beginPath();
      ctx.arc(x(record[0]), y(record[column]), 5, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

plotScaling();
updateSliders();
run();

function showFieldComparison(result) {
  const comparison = result.comparison;
  $("field-lab").hidden = !comparison;
  if (!comparison) return;
  const selector = $("field-model");
  selector.hidden = $("field-output").hidden = !comparison.models;
  if (!comparison.models) {
    write("field-caption", comparison.note);
    return;
  }
  const names = Object.keys(comparison.models);
  const previous = selector.value;
  selector.replaceChildren(...names.map(name => new Option(name, name)));
  if (names.includes(previous)) selector.value = previous;
  selector.hidden = names.length === 1;
  const last = result.frames[result.frames.length - 1];
  function draw(id, data, low, high) {
    const canvas = $(id);
    canvas.width = result.columns;
    canvas.height = result.rows;
    const ctx = canvas.getContext("2d");
    data.forEach((v, i) => {
      const channels = color(v, {scaleMin:low,scaleMax:high});
      ctx.fillStyle = "rgb(" + channels.join(",") + ")";
      ctx.fillRect(i % result.columns, result.rows - 1 - Math.floor(i / result.columns), 1, 1);
    });
  }
  selector.onchange = () => {
    const model = comparison.models[selector.value];
    const low = Math.min(...last.field,...model.field);
    const high = Math.max(...last.field,...model.field);
    const errors = model.field.map((v,i) => Math.abs(v-last.field[i]));
    const maxError = Math.max(...errors);
    draw("reference-map",last.field,low,high);
    draw("predicted-map",model.field,low,high);
    draw("error-map",errors,0,maxError);
    write("field-caption",selector.value + " at " + decimal(last.time) + " s (final frame)");
    write("map-range","Blue to white · Both fields " + decimal(low) + "–" + decimal(high)
      + " °C · Error 0–" + decimal(maxError,4) + " K");
    write("field-mae",decimal(model.mae,4)+" K");
    write("field-peak",decimal(model.peak_mae,4)+" K");
    write("field-time",decimal(model.seconds*1000,2)+" ms");
  };
  selector.onchange();
}
