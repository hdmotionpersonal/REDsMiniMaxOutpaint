import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const simpleFields = new Set(["prompt","seed","turbo","turbo_steps","normal_steps","outpaint_editor","h3_live"]);

function setupModes(node, root) {
    const tabs = [...root.querySelectorAll("[data-mode]")];
    const sockets = [["custom_sampler","SAMPLER"],["custom_sigmas","SIGMAS"]];
    node.properties ??= {};
    function apply(mode, user = false) {
        const simple = mode !== "Advanced";
        node.properties.redsMode = simple ? "Simple" : "Advanced";
        for (const tab of tabs) {
            const active = tab.dataset.mode === node.properties.redsMode;
            tab.setAttribute("aria-pressed",String(active));
            tab.style.background = active ? "#65e5d1" : "transparent";
            tab.style.color = active ? "#102129" : "#bed0d5";
        }
        for (const w of node.widgets) {
            if (["source_file","preview_every","preview_fps"].includes(w.name)) w.hidden = true;
            else if (!simpleFields.has(w.name)) w.hidden = simple;
        }
        // Preserve linked slots and their graph indices during configuration.
        const optional = node.inputs.filter(i => sockets.some(([name]) => i.name===name));
        if (simple && optional.every(i => i.link == null)) {
            for (const slot of optional.reverse()) node.removeInput(node.inputs.indexOf(slot));
        } else if (!simple) {
            for (const [name,type] of sockets) {
                if (!node.inputs.some(i => i.name===name)) node.addInput(name,type);
            }
        }
        node.setSize([Math.max(540,node.size[0]), Math.max(simple ? 960 : 1700,node.computeSize()[1])]);
        node.setDirtyCanvas(true,true);
        if (user) node.graph?.change();
    }
    for (const tab of tabs) tab.onclick = () => apply(tab.dataset.mode,true);
    const restore = () => apply(node.properties.redsMode);
    const configured = node.onConfigure;
    node.onConfigure = function(...args) { configured?.apply(this,args); queueMicrotask(restore); };
    queueMicrotask(restore);
}

function editor(node) {
    const root = document.createElement("div");
    root.style.cssText = "display:flex;flex-direction:column;gap:6px;color:#d4e4e5;background:#15191e;padding:8px;box-sizing:border-box;font:12px system-ui;border-radius:8px";
    root.innerHTML = `<div style="display:flex;padding:3px;background:#0b0f14;border-radius:7px;gap:3px">
        <button data-mode="Simple">Simple</button><button data-mode="Advanced">Advanced</button></div>
        <div class="reds-tools" style="display:flex;align-items:center;gap:6px">
        <button>Load Video</button><span style="flex:1"></span>
        <button title="Extend right and bottom to multiples of 32">Snap 32</button>
        <button>Reset</button><button title="Fit canvas">100%</button></div>
        <canvas style="width:100%;height:230px;touch-action:none"></canvas>
        <div style="display:flex;gap:8px;align-items:center"><input type="range" min="0" max="0" value="0" style="flex:1;accent-color:#65e5d1"><output>—</output></div>`;
    for (const button of root.querySelectorAll("button")) {
        button.style.cssText = "background:#65e5d1;color:#102129;border:0;border-radius:5px;padding:5px 11px;font:600 12px system-ui;cursor:pointer;white-space:nowrap";
        if (button.dataset.mode) button.style.flex = "1";
    }
    const [load, snap, reset, fit] = root.querySelectorAll(".reds-tools button");
    const canvas = root.querySelector("canvas"), ctx = canvas.getContext("2d");
    const slider = root.querySelector("input"), count = root.querySelector("output");
    const status = root.querySelector("span");
    status.style.cssText = "flex:1;text-align:center;font-size:11px;min-width:0";
    const widget = name => node.widgets.find(w => w.name === name);
    const get = name => Number(widget(name)?.value || 0);
    const sides = ["left","right","top","bottom"];
    let meta, image, serial = 0, drag, box, request;
    let zoom = 1, offsetX = 0, offsetY = 0, pan;
    function fitView() { zoom = 1; offsetX = offsetY = 0; draw(); }
    fit.onclick = fitView;
    canvas.ondblclick = fitView;
    canvas.addEventListener("wheel", e => {
        e.preventDefault();
        e.stopPropagation();
        if (!meta || drag || pan) return;
        const [x,y] = point(e);
        const next = Math.min(16,Math.max(.2,zoom*Math.exp(-e.deltaY*(e.deltaMode ? .04 : .0015))));
        const ratio = next/zoom;
        offsetX = offsetX*ratio + (x-canvas.clientWidth/2)*(1-ratio);
        offsetY = offsetY*ratio + (y-115)*(1-ratio);
        zoom = next;
        draw();
    },{passive:false});
    const clamp = v => Math.max(0, Math.min(8192, Math.round(v)));
    function put(name, value) {
        const w = widget(name);
        w.value = clamp(value);
        w.callback?.(w.value);
        node.setDirtyCanvas(true, true);
    }
    function draw() {
        const width = canvas.clientWidth || 460, height = 230;
        canvas.width = width * 2;
        canvas.height = height * 2;
        ctx.scale(2, 2);
        ctx.fillStyle = "#0b0f14";
        ctx.fillRect(0, 0, width, height);
        ctx.fillStyle = "#b5c7ce";
        ctx.font = "12px system-ui";
        ctx.textAlign = "center";
        if (!meta) {
            ctx.fillText("Select a clip with Load Video", width/2, 115);
            return;
        }
        const {width:w, height:h} = meta;
        const [l,r,t,b] = sides.map(get);
        const W = w+l+r, H = h+t+b;
        const s = drag?.scale ?? zoom*Math.min((width-44)/W, (height-40)/H);
        const x = drag?.x ?? (width-W*s)/2+l*s+offsetX, y = drag?.y ?? (height-H*s)/2+t*s+offsetY;
        const L = x-l*s, R = x+(w+r)*s, T = y-t*s, B = y+(h+b)*s;
        box = {L,R,T,B,x,y,scale:s};
        fit.textContent = Math.round(zoom*100)+"%";
        const valid = !(W%32 || H%32) && W*H>w*h;
        const color = valid ? "#65e5d1" : "#ffad69";
        const f = Math.floor(get("feather_px")*get("feather_strength")/100 + .5);
        status.textContent = W+" × "+H+"  ·  "+f+" px"+(valid ? "" : "  ·  Snap");
        status.style.color = color;
        ctx.fillStyle = "#16434a";
        ctx.fillRect(L,T,W*s,H*s);
        if (image) ctx.drawImage(image,x,y,w*s,h*s);
        ctx.save();
        ctx.beginPath(); ctx.rect(x,y,w*s,h*s); ctx.clip();
        if (f) for (const [i,margin] of [l,r,t,b].entries()) {
            if (!margin) continue;
            const a = i===1 ? w : 0, c = i===3 ? h : 0;
            const grad = ctx.createLinearGradient(x+a*s,y+c*s,
                x+(a+[f,-f,0,0][i])*s,y+(c+[0,0,f,-f][i])*s);
            grad.addColorStop(0,"#ffb347b0"); grad.addColorStop(1,"#ffb34700");
            ctx.fillStyle = grad; ctx.fillRect(x,y,w*s,h*s);
        }
        ctx.restore();
        ctx.strokeStyle = "#ffffff99"; ctx.setLineDash([4,4]); ctx.strokeRect(x,y,w*s,h*s);
        ctx.setLineDash([]); ctx.strokeStyle = ctx.fillStyle = color;
        ctx.lineWidth = 1.5; ctx.strokeRect(L,T,W*s,H*s);
        for (const a of [L,(L+R)/2,R]) for (const c of [T,(T+B)/2,B])
            if (a===L || a===R || c===T || c===B) ctx.fillRect(a-4,c-4,8,8);
    }
    function point(e) {
        const rect = canvas.getBoundingClientRect();
        return [(e.clientX-rect.left)*canvas.clientWidth/rect.width,(e.clientY-rect.top)*230/rect.height];
    }
    function hit(x,y) {
        if (!box) return [];
        const {L,R,T,B} = box;
        if (x<L-10 || x>R+10 || y<T-10 || y>B+10) return [];
        return [Math.abs(x-L)<10?"left":Math.abs(x-R)<10?"right":null,
                Math.abs(y-T)<10?"top":Math.abs(y-B)<10?"bottom":null].filter(Boolean);
    }
    canvas.onpointerdown = e => {
        const edges = hit(...point(e));
        if (!box) return;
        if (e.button === 1 || !edges.length) {
            const [x,y] = point(e);
            pan = [x-offsetX,y-offsetY];
        } else drag = {...box, edges};
        canvas.setPointerCapture(e.pointerId);
        e.preventDefault();
    };
    canvas.onpointermove = e => {
        const [x,y] = point(e);
        if (pan) {
            offsetX = x-pan[0]; offsetY = y-pan[1];
            canvas.style.cursor = "grabbing"; draw(); return;
        }
        const edges = drag?.edges ?? hit(x,y);
        canvas.style.cursor = edges.length===2 ? (["lefttop","rightbottom"].includes(edges.join(""))?"nwse-resize":"nesw-resize")
            : edges.length ? (sides.indexOf(edges[0])<2?"ew-resize":"ns-resize") : "default";
        if (!drag) return;
        const dx = (x-drag.x)/drag.scale, dy = (y-drag.y)/drag.scale;
        const values = [-dx,dx-meta.width,-dy,dy-meta.height];
        for (const edge of edges) {
            const i = sides.indexOf(edge);
            const base = (i<2 ? meta.width : meta.height) + get(sides[i^1]);
            const min = (32-base%32)%32;
            put(edge,Math.max(min,Math.round((base+values[i])/32)*32-base));
        }
        draw();
    };
    canvas.onlostpointercapture = () => { drag = pan = null; draw(); };
    snap.onclick = () => {
        if (!meta) return;
        for (const [a,b,size] of [["left","right",meta.width],["top","bottom",meta.height]])
            put(b,get(b)+(32-(size+get(a)+get(b))%32)%32);
        draw();
    };
    reset.onclick = () => { sides.forEach(k => put(k,0)); draw(); };
    const source = widget("source_file");
    const picker = document.createElement("input");
    picker.type = "file";
    picker.accept = ".mp4,.mov,.mkv,.webm,.avi,.m4v";
    load.onclick = () => { picker.value = ""; picker.click(); };
    let controller;
    async function showFrame(index) {
        const token = ++serial;
        controller?.abort();
        controller = new AbortController();
        const filename = source.value;
        if (!filename) return;
        try {
            const query = new URLSearchParams({file:filename,frame:String(index)});
            const response = await api.fetchApi("/reds_outpaint/frame?"+query, {signal:controller.signal});
            if (!response.ok) throw new Error("Cannot read frame");
            const bitmap = await createImageBitmap(await response.blob());
            if (token !== serial) { bitmap.close(); return; }
            image?.close();
            image = bitmap;
            const value = key => Number(response.headers.get("X-"+key));
            meta = {width:value("Width"),height:value("Height"),frames:value("Frames"),fps:value("Fps")};
            slider.max = meta.frames-1;
            slider.disabled = meta.frames < 2;
            count.textContent = (index+1)+" / "+meta.frames+" · "+Number(meta.fps.toFixed(3))+" fps";
            count.style.color = meta.fps===24 ? "" : "#ffad69";
            draw();
        } catch (error) {
            if (token === serial) count.textContent = "Cannot read video frame";
        }
    }
    function refresh() {
        ++serial;
        clearTimeout(request);
        image?.close(); image = null; meta = null; box = null;
        slider.value = 0; slider.disabled = true;
        status.textContent = "";
        count.textContent = source.value ? "Loading…" : "—";
        draw();
        fitView();
        showFrame(0);
    }
    picker.onchange = async () => {
        const file = picker.files?.[0];
        if (!file) return;
        load.disabled = true;
        load.textContent = "Uploading…";
        const form = new FormData();
        form.append("image",file,file.name);
        form.append("subfolder","reds_outpaint");
        try {
            const response = await api.fetchApi("/upload/image",{method:"POST",body:form});
            if (!response.ok) throw new Error("Upload failed ("+response.status+")");
            const result = await response.json();
            source.value = [result.subfolder,result.name].filter(Boolean).join("/");
            node.graph?.change();
            node.setDirtyCanvas(true,true);
            refresh();
        } catch (error) {
            count.textContent = error.message;
        } finally {
            load.disabled = false;
            load.textContent = "Load Video";
        }
    };
    slider.oninput = () => {
        const index = Number(slider.value);
        clearTimeout(request);
        ++serial;
        count.textContent = (index+1)+" / "+meta.frames;
        request = setTimeout(() => showFrame(index),55);
    };
    const changed = source.callback;
    source.callback = function(...args) { changed?.apply(this,args); refresh(); };
    const configured = node.onConfigure;
    node.onConfigure = function(...args) { configured?.apply(this,args); refresh(); };
    for (const key of [...sides,"feather_px","feather_strength"]) {
        const w = widget(key), old = w.callback;
        w.callback = function(...args) { old?.apply(this,args); draw(); };
    }
    root.onpointerdown = e => e.stopPropagation();
    const dom = node.addDOMWidget("outpaint_editor","reds_canvas",root,{serialize:false,hideOnZoom:false});
    dom.computeSize = width => [width,361];
    node.widgets.splice(node.widgets.indexOf(dom),1);
    node.widgets.splice(1,0,dom);
    const resize = new ResizeObserver(draw);
    resize.observe(canvas);
    const disposeLive = livePlayer(node);
    const removed = node.onRemoved;
    node.onRemoved = function(...args) {
        ++serial; controller?.abort(); clearTimeout(request); image?.close();
        disposeLive(); resize.disconnect(); removed?.apply(this,args);
    };
    refresh();
    setupModes(node,root);
    draw();
}

function livePlayer(node) {
    const panel = document.createElement("div");
    panel.style.cssText = "display:flex;flex-direction:column;gap:6px;padding:9px;background:#15191e;color:#dbebee;font:12px system-ui;box-sizing:border-box;border-radius:8px";
    panel.innerHTML = `<div style="display:flex;gap:10px;align-items:center">
        <select title="Preview step" style="max-width:100px"><option value="live">Live</option></select><span>Waiting for sampler</span>
        <label style="margin-left:auto;display:flex;gap:6px;align-items:center">FPS
        <input type="range" min="1" max="60" style="width:110px;accent-color:#65e5d1">
        <strong style="min-width:2ch"></strong></label></div>
        <canvas style="object-fit:contain;flex:1;min-height:0;width:100%;background:#0b0f14"></canvas>
        <img style="display:none;object-fit:contain;flex:1;min-height:0;width:100%">
        <div style="display:flex;gap:8px;align-items:center">
        <button disabled>Pause</button><input type="range" min="0" max="0" value="0" disabled style="flex:1;accent-color:#65e5d1"><output>—</output></div>`;
    const play = panel.querySelector("button");
    const img = panel.querySelector("img"), range = panel.querySelector("button + input");
    const speed = panel.querySelector("label input"), readout = panel.querySelector("strong");
    const fpsWidget = node.widgets.find(w => w.name === "preview_fps");
    const label = panel.querySelector("span"), count = panel.querySelector("output");
    let frames = [], index = 0, timer, fps = 12, paused = false, run;
    const screen = panel.querySelector("canvas"), ctx = screen.getContext("2d");
    const steps = panel.querySelector("select"), history = new Map();
    let generation = 0, latest, fallback;
    const release = list => list.forEach(frame => frame.close());
    const render = () => {
        if (!frames.length) return;
        index %= frames.length;
        const frame = frames[index];
        if (screen.width!==frame.displayWidth || screen.height!==frame.displayHeight) {
            screen.width = frame.displayWidth; screen.height = frame.displayHeight;
        }
        ctx.drawImage(frame,0,0);
        range.value = index;
        count.textContent = (index+1)+" / "+frames.length+" · "+fps+" fps";
    };
    function schedule() {
        clearInterval(timer);
        play.textContent = paused ? "Play" : "Pause";
        if (!paused && frames.length>1) timer = setInterval(() => {
            if (!node.flags?.collapsed && !document.hidden) { index++; render(); }
        },1000/fps);
    }
    function syncSpeed() {
        fps = Math.max(1,Math.min(60,Number(fpsWidget.value)||12));
        speed.value = fps;
        readout.textContent = fps;
        render(); schedule();
    }
    speed.oninput = () => {
        fpsWidget.value = Number(speed.value);
        syncSpeed();
    };
    speed.onchange = () => node.graph?.change();
    const configured = node.onConfigure;
    node.onConfigure = function(...args) { configured?.apply(this,args); syncSpeed(); };
    syncSpeed();
    async function showStep(step) {
        const item = history.get(step);
        if (!item) return;
        const token = ++generation, next = [];
        let decoder;
        try {
            decoder = new ImageDecoder({data:await item.blob.arrayBuffer(),type:"image/webp"});
            await decoder.tracks.ready;
            const length = decoder.tracks.selectedTrack.frameCount;
            for (let i=0;i<length;i++) {
                next.push((await decoder.decode({frameIndex:i})).image);
                if (token!==generation) { release(next); return; }
            }
            if (!length) throw new Error("Empty preview");
        } catch {
            release(next); next.length = 0;
        } finally { decoder?.close(); }
        if (token!==generation) return;
        const wasPlaying = frames.length>1;
        release(frames);
        frames = next;
        if (fallback) URL.revokeObjectURL(fallback);
        screen.style.display = frames.length ? "block" : "none";
        img.style.display = frames.length ? "none" : "block";
        if (!frames.length) {
            fallback = URL.createObjectURL(item.blob);
            img.src = fallback;
            count.textContent = "Native WebP";
        }
        speed.disabled = !frames.length;
        label.textContent = "Step "+step+" / "+item.total+" · "+item.decoder;
        range.max = Math.max(0,frames.length-1);
        play.disabled = range.disabled = frames.length<2;
        render();
        if (wasPlaying !== (frames.length>1)) schedule();
    }
    steps.onchange = () => showStep(steps.value==="live" ? latest : Number(steps.value));
    const receive = ({detail:d}) => {
        if (String(node.id)!==String(d.id) || !d.webp) return;
        if (run !== d.run) {
            run = d.run; index = 0; paused = false;
            history.clear(); steps.options.length = 1; steps.value = "live";
            clearInterval(timer); release(frames); frames = [];
        }
        latest = d.step;
        if (!history.has(latest)) steps.add(new Option("Step "+latest,String(latest)));
        const bytes = Uint8Array.from(atob(d.webp),c=>c.charCodeAt(0));
        history.set(latest,{blob:new Blob([bytes],{type:"image/webp"}),total:d.total,decoder:d.decoder});
        if (steps.value==="live") showStep(latest);
    };
    play.onclick = () => { paused = !paused; schedule(); };
    range.oninput = () => { paused = true; index = Number(range.value); render(); schedule(); };
    panel.onpointerdown = e => e.stopPropagation();
    const view = node.addDOMWidget("h3_live","reds_video",panel,{serialize:false,hideOnZoom:false});
    view.computeSize = width => [width,310];
    api.addEventListener("reds.h3.preview",receive);
    return () => { ++generation; release(frames); history.clear(); if(fallback) URL.revokeObjectURL(fallback); clearInterval(timer); api.removeEventListener("reds.h3.preview",receive); };
}

app.registerExtension({
    name:"reds.minimax.outpaint",
    async beforeRegisterNodeDef(type, data) {
        if (data.name !== "Red'sMiniMaxOutpaint") return;
        const created = type.prototype.onNodeCreated;
        type.prototype.onNodeCreated = function(...args) { created?.apply(this,args); editor(this); };
    }
});
