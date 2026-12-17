"use strict";

const $ = id => document.getElementById(id);
const form = $("config");
const thermal = $("thermal");
const history = $("history");
const state = { result: null, config: null, frame: 0, view: "map", probe: null, timer: null, bounds: null };
const palette = [[20,40,93],[35,107,181],[24,166,157],[233,205,76],[240,123,50],[189,38,61],[255,242,206]];
const decimal = (value, digits=2) => Number(value).toFixed(digits);

function color(value) {
  const {scaleMin, scaleMax} = state.result;
  const position = Math.max(0, Math.min(1, (value-scaleMin)/Math.max(scaleMax-scaleMin, 1e-9))) * (palette.length-1);
  const i = Math.min(palette.length-2, Math.floor(position));
  return palette[i].map((channel,j) => Math.round(channel+(palette[i+1][j]-channel)*(position-i)));
}

function rgb(value) { return `rgb(${color(value).join(",")})`; }
function write(id, value) { $(id).textContent = value; }

function readConfig() {
  return Object.fromEntries([...new FormData(form)].map(([key,value]) => [key, key === "material" ? value : Number(value)]));
}

function updateSliders() {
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

function plotSurface(frame) {
  const ctx = thermal.getContext("2d"), {rows,columns,scaleMin,scaleMax} = state.result;
  ctx.clearRect(0,0,thermal.width,thermal.height);
  state.bounds = null;
  const c = state.config;
  const range = Math.max(scaleMax-scaleMin, 1e-9), aspect=c.width/c.height;
  const horizontal = Math.min(390/Math.max(aspect,1),390), depth = horizontal * 0.42;
  function project(x,y,value) {
    const u=(x/(columns-1)-0.5)*horizontal*aspect;
    const v=(y/(rows-1)-0.5)*horizontal;
    return [450+u-v, 330+(u+v)*depth/horizontal-(value-scaleMin)/range*225];
  }
  const corners = [[0,0],[columns-1,0],[columns-1,rows-1],[0,rows-1]];
  ctx.beginPath(); corners.forEach(([x,y],i)=>{const p=project(x,y,scaleMin);i?ctx.lineTo(...p):ctx.moveTo(...p);}); ctx.closePath();
  ctx.fillStyle="#152740"; ctx.fill(); ctx.strokeStyle="#56708e"; ctx.stroke();
  // Painter's order: diagonal rows put the nearer faces over the farther ones.
  for (let diagonal=0;diagonal<rows+columns-3;diagonal++) {
    for (let y=0;y<rows-1;y++) {
      const x=diagonal-y;
      if(x<0||x>=columns-1) continue;
      const nodes=[[x,y],[x+1,y],[x+1,y+1],[x,y+1]];
      const values=nodes.map(([i,j])=>frame.field[j*columns+i]);
      ctx.beginPath();nodes.forEach(([i,j],k)=>{const p=project(i,j,values[k]);k?ctx.lineTo(...p):ctx.moveTo(...p);});ctx.closePath();
      ctx.fillStyle=rgb(values.reduce((a,b)=>a+b,0)/4);ctx.fill();ctx.strokeStyle="rgba(8,15,30,.22)";ctx.lineWidth=.6;ctx.stroke();
    }
  }
  const base=project(0,0,scaleMin), top=project(0,0,scaleMax);
  ctx.strokeStyle="#9eb2ce";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(base[0]-12,base[1]);ctx.lineTo(top[0]-12,top[1]);ctx.stroke();
  ctx.font="14px Segoe UI";ctx.fillStyle="#b8c9df";ctx.textAlign="right";ctx.fillText(`${decimal(scaleMax,1)} °C`,top[0]-17,top[1]);ctx.fillText(`${decimal(scaleMin,1)} °C`,base[0]-17,base[1]);
}

function plotHistory() {
  const ctx=history.getContext("2d"), {frames,scaleMin,scaleMax,columns}=state.result;
  const w=history.width,h=history.height,left=60,right=w-18,top=14,bottom=h-32;
  const range=Math.max(scaleMax-scaleMin,1), duration=frames.at(-1).time;
  const xp=t=>left+t/duration*(right-left),yp=v=>bottom-(v-scaleMin)/range*(bottom-top);
  ctx.clearRect(0,0,w,h);ctx.font="13px Segoe UI";ctx.fillStyle="#91a3bd";ctx.strokeStyle="#2d4057";ctx.lineWidth=1;
  for(let i=0;i<=4;i++){const v=scaleMin+range*i/4,y=yp(v);ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(right,y);ctx.stroke();ctx.textAlign="right";ctx.fillText(`${decimal(v,1)}°`,left-8,y+4);}
  for(let i=0;i<=5;i++){const t=duration*i/5;ctx.textAlign="center";ctx.fillText(`${decimal(t,1)} s`,xp(t),h-9);}
  function series(get,color){ctx.strokeStyle=color;ctx.lineWidth=2.5;ctx.beginPath();frames.forEach((f,i)=>{const x=xp(f.time),y=yp(get(f));i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();}
  series(f=>f.peak,"#ffb05b");series(f=>f.mean,"#8cb8ff");
  if(state.probe)series(f=>f.field[state.probe.y*columns+state.probe.x],"#52d9ca");
  ctx.strokeStyle="#dce6f5";ctx.setLineDash([4,5]);ctx.beginPath();ctx.moveTo(xp(frames[state.frame].time),top);ctx.lineTo(xp(frames[state.frame].time),bottom);ctx.stroke();ctx.setLineDash([]);
}

function render() {
  if(!state.result)return;
  const r=state.result,c=state.config,frame=r.frames[state.frame];
  write("peak",`${decimal(frame.peak,1)} °C`);write("mean",`${decimal(frame.mean,1)} °C`);
  write("elapsed",`${decimal(frame.time)} s`);write("runtime",`${decimal(r.solverSeconds*1000,0)} ms`);
  write("timeline-time",`${decimal(frame.time)} s`);$("timeline").value=state.frame;
  write("scale-max",decimal(r.scaleMax,1));write("scale-min",decimal(r.scaleMin,1));
  write("geometry",`${r.columns} × ${r.rows} nodes · ${c.width} × ${c.height} mm`);
  if(state.probe){const p=state.probe;write("probe",`Probe (${decimal(p.x*c.width/(r.columns-1),1)}, ${decimal(p.y*c.height/(r.rows-1),1)} mm): ${decimal(frame.field[p.y*r.columns+p.x],2)} °C`);}else write("probe","Probe —");
  write("backend",r.backend==="numpy"?"NumPy CPU":"Python CPU");write("steps",r.steps.toLocaleString());write("dt",r.dt.toPrecision(4));write("diffusivity",r.diffusivity.toExponential(3));write("conductivity",r.conductivity);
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
    const response=await fetch("/api/simulate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(config)});
    const result=await response.json();if(!response.ok)throw new Error(result.error||"Simulation failed.");
    state.config=config;state.result=result;state.frame=result.frames.length-1;
    state.probe={x:Math.round(config.sourceX*(result.columns-1)),y:Math.round(config.sourceY*(result.rows-1))};
    $("timeline").max=result.frames.length-1;render();write("connection","Solver ready");$("connection").classList.add("ready");
  }catch(error){write("error",error.message);$("error").hidden=false;write("connection","Simulation unavailable");}
  finally{button.disabled=false;button.innerHTML="Run simulation <span>→</span>";}
}

function setView(view){state.view=view;for(const mode of ["map","surface"]){const b=$(`view-${mode}`);b.classList.toggle("selected",mode===view);b.setAttribute("aria-pressed",String(mode===view));}render();}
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
updateSliders();run();
