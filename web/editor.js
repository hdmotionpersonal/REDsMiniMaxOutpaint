import { mountDownloads } from "./downloads.js";
import { layout, tools } from "./canvas_tools.js";
import { mountPreview } from "./preview_override.js";
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const promptHeight = 10 * 16 + 8;
const simpleFields = new Set(["left","right","top","bottom","feather_px","prompt","seed","turbo","turbo_steps","normal_steps","outpaint_editor","h3_live"]);

function groupWidgets(node) {
    const find = name => node.widgets.findIndex(w => w.name === name);
    // ComfyUI appends optional controls after all required widgets.
    for (const [name, before] of [["token_budget","text_encoder"], ["preview_refine","preview_fps"]]) {
        const index = find(name);
        if (index < 0 || find(before) < 0) continue;
        const [widget] = node.widgets.splice(index, 1);
        node.widgets.splice(find(before), 0, widget);
    }
    const dividers = new Set();
    for (const name of ["model", "sampler", "low_vram_attention", "sliding_window", "live_preview"]) {
        const divider = {
            name: "reds_gap_" + name, type: "reds_gap", value: null,
            options: {serialize:false}, serialize:false,
            computeSize: width => [width, 12],
            draw(ctx, node, width, y) {
                ctx.save();
                ctx.fillStyle = "rgba(160,180,184,0.25)";
                ctx.fillRect(16, y + 6, width - 32, 1);
                ctx.restore();
            }
        };
        node.widgets.splice(find(name), 0, divider);
        dividers.add(divider);
    }
    return dividers;
}

function setupModes(node, root, setSocketTips, dividers) {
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
        const value = name => node.widgets.find(w => w.name === name)?.value;
        const linked = name => node.inputs.some(i => i.name === name && i.link != null);
        const external = linked("external_model");
        for (const widget of node.widgets) {
            if (widget.name === "model" || widget.name === "low_vram_attention")
                widget.disabled = external;
        }
        const turbo = value("turbo"), live = value("live_preview");
        const inactive = new Set(["source_file","suppress_default_preview","preview_every","preview_fps","audio_vae"]);
        if (!turbo) inactive.add("turbo_lora").add("turbo_strength").add("turbo_steps");
        else inactive.add("normal_steps");
        if (value("lora") === "None") inactive.add("lora_strength");
        if (!value("feather_px")) inactive.add("feather_strength");
        if (value("sliding_window") !== true) {
            inactive.add("window_frames").add("window_overlap").add("sequential_steps").add("carry_frames").add("fuse_method");
        } else {
            if (!value("sequential_steps")) inactive.add("carry_frames");
            if (!linked("custom_sigmas") && value("sequential_steps") >= value(turbo ? "turbo_steps" : "normal_steps"))
                inactive.add("fuse_method");
        }
        if (external || !value("low_vram_attention")) inactive.add("head_chunks");
        if (!value("chunk_feed_forward")) inactive.add("ffn_chunks").add("seq_threshold");
        if (linked("custom_sampler")) inactive.add("sampler");
        if (linked("custom_sigmas")) inactive.add("scheduler").add("denoise").add("normal_steps").add("turbo_steps");
        let divider;
        for (const w of node.widgets) {
            if (dividers.has(w)) {
                divider = w;
                w.hidden = true;
                continue;
            }
            const preview = w.name === "h3_live" || w.name?.startsWith("preview_");
            w.hidden = inactive.has(w.name) || (simple && !simpleFields.has(w.name)) || (!live && preview);
            if (!w.hidden && divider) {
                divider.hidden = false;
                divider = null;
            }
        }
        // Older saved graphs may restore only the original socket list.
        for (const name of ["ref_image_1","ref_image_2","ref_image_3"]) {
            if (!node.inputs.some(i => i.name === name)) node.addInput(name,"IMAGE");
        }
        if (!node.inputs.some(i => i.name === "external_model")) node.addInput("external_model","MODEL");
        // Preserve linked slots and their graph indices during configuration.
        const optional = node.inputs.filter(i => sockets.some(([name]) => i.name===name));
        if (simple && optional.every(i => i.link == null)) {
            for (const slot of optional.reverse()) node.removeInput(node.inputs.indexOf(slot));
        } else if (!simple) {
            for (const [name,type] of sockets) {
                if (!node.inputs.some(i => i.name===name)) node.addInput(name,type);
            }
        }
        setSocketTips();
        // LiteGraph counts visible widget rows and standalone sockets once.
        // node.inputs also contains the sockets attached to widget rows.
        node.setSize([Math.max(540,node.size[0]), node.computeSize()[1]]);
        node.setDirtyCanvas(true,true);
        if (user) node.graph?.change();
    }
    for (const tab of tabs) tab.onclick = () => apply(tab.dataset.mode,true);
    const restore = () => apply(node.properties.redsMode);
    let pending = false;
    function schedule() {
        if (pending) return;
        pending = true;
        queueMicrotask(() => { pending = false; restore(); });
    }
    function observe(target, method) {
        const previous = target[method];
        target[method] = function(...args) {
            const result = previous?.apply(this,args);
            schedule();
            return result;
        };
    }
    for (const w of node.widgets) {
        if (["turbo","live_preview","sliding_window","sequential_steps","turbo_steps","normal_steps","lora","low_vram_attention","chunk_feed_forward","feather_px"].includes(w.name))
            observe(w, "callback");
    }
    observe(node, "onConfigure");
    observe(node, "onConnectionsChange");
    queueMicrotask(restore);
}

function editor(node, data) {
    // Initialize only on creation. ComfyUI restores saved values during configure.
    node.properties ??= {};
    node.properties.redsMode = "Simple";
    for (const [name, value] of Object.entries({sliding_window:false, turbo:true, live_preview:true})) {
        const toggle = node.widgets.find(w => w.name === name);
        if (toggle) toggle.value = value;
    }
    const promptWidget = node.widgets.find(w => w.name === "prompt");
    if (promptWidget) {
        promptWidget.options ??= {};
        promptWidget.options.getMinHeight = () => promptHeight;
        promptWidget.options.getMaxHeight = () => promptHeight;
        promptWidget.computeSize = width => [width, promptHeight];
        const field = promptWidget.inputEl ?? promptWidget.element;
        if (field) {
            field.rows = 10;
            Object.assign(field.style, {
                lineHeight:"16px", paddingBlock:"4px", boxSizing:"border-box",
                maxHeight:promptHeight+"px", overflowY:"auto", resize:"none"
            });
        }
    }
    const root = document.createElement("div");
    root.style.cssText = "display:flex;flex-direction:column;gap:6px;color:#d4e4e5;background:#15191e;padding:8px;box-sizing:border-box;font:12px system-ui;border-radius:8px";
    root.innerHTML = `<div style="display:flex;padding:3px;background:#0b0f14;border-radius:7px;gap:3px">
        <button data-mode="Simple">Simple</button><button data-mode="Advanced">Advanced</button></div>
        <div class="reds-tools" style="display:flex;align-items:center;gap:6px">
        <button>Load Video</button><div style="flex:1"></div>
        <button></button><button></button>
        <button></button><button></button>
        <button title="Extend right and bottom to multiples of 32">Snap 32</button>
        <button>Reset</button><button title="Fit canvas">100%</button></div>
        <canvas style="width:100%;height:230px;touch-action:none"></canvas>
        <div style="display:flex;gap:8px;align-items:center"><input type="range" min="0" max="0" value="0" style="flex:1;accent-color:#65e5d1"><span></span><output>—</output></div>`;
    for (const button of root.querySelectorAll("button")) {
        button.style.cssText = "background:#65e5d1;color:#102129;border:0;border-radius:5px;padding:5px 8px;font:600 12px system-ui;cursor:pointer;white-space:nowrap";
        if (button.dataset.mode) button.style.flex = "1";
    }
    const [load, centerH, centerV, crop, ratio, snap, reset, fit] = root.querySelectorAll(".reds-tools button");
    const canvas = root.querySelector("canvas"), ctx = canvas.getContext("2d");
    const slider = root.querySelector("input"), count = root.querySelector("output");
    const status = root.querySelector("span");
    status.style.cssText = "flex:1;text-align:center;font-size:11px;min-width:0";
    const widget = name => node.widgets.find(w => w.name === name);
    const get = name => Number(widget(name)?.value || 0);
    load.title = "Choose a 24 fps clip. The original soundtrack is available on the audio output.";
    snap.title = "Extend the right and bottom margins until both dimensions are multiples of 32.";
    reset.title = "Fit the full video to the smallest canvas for the selected ratio.";
    fit.title = "Fit the canvas to the editor and reset the pan position.";
    canvas.title = "Drag edges or corners to expand. Scroll to zoom, drag the video to move it, middle-drag to pan, or double-click to fit.";
    slider.title = "Scrub the source video to check the margins on other frames.";
    root.querySelector('[data-mode="Simple"]').title = "Show essential controls. Advanced settings stay active.";
    root.querySelector('[data-mode="Advanced"]').title = "Show the token budget, models, sampling, memory and preview settings.";
    const specs = {...data.input.required, ...data.input.optional};
    for (const w of node.widgets) {
        const tip = specs[w.name]?.[1]?.tooltip;
        if (tip) w.tooltip = tip;
        if (tip && w.inputEl) w.inputEl.title = tip;
        if (w.name === "control_after_generate") w.tooltip = "Keep, increment, decrement or randomize the seed after each run.";
    }
    const setSocketTips = () => {
        for (const socket of node.inputs) {
            const tip = specs[socket.name]?.[1]?.tooltip;
            if (tip) socket.tooltip = tip;
        }
    };
    const sides = ["left","right","top","bottom"];
    let meta, image, serial = 0, drag, box, request;
    let zoom = 1, offsetX = 0, offsetY = 0, pan, move;
    function fitView() { zoom = 1; offsetX = offsetY = 0; draw(); }
    fit.onclick = fitView;
    canvas.ondblclick = fitView;
    canvas.addEventListener("wheel", e => {
        e.preventDefault();
        e.stopPropagation();
        if (!meta || drag || pan || move) return;
        const [x,y] = point(e);
        const next = Math.min(16,Math.max(.2,zoom*Math.exp(-e.deltaY*(e.deltaMode ? .04 : .0015))));
        const ratio = next/zoom;
        offsetX = offsetX*ratio + (x-canvas.clientWidth/2)*(1-ratio);
        offsetY = offsetY*ratio + (y-115)*(1-ratio);
        zoom = next;
        draw();
    },{passive:false});
    function update(values) {
        if (!values) return false;
        for (const [i, value] of values.entries()) widget(sides[i]).value = value;
        node.setDirtyCanvas(true, true);
        draw();
        return true;
    }
    function arrange(values, edges = [], placement = []) {
        return layout(meta, values, !!node.properties.redsCrop, node.properties.redsRatio, edges, placement);
    }
    function align(clear = false) {
        if (!meta) return true;
        return update(arrange(clear ? [0,0,0,0] : sides.map(get)));
    }
    function position(left,top) {
        update(arrange(sides.map(get), [], [left,top]));
    }
    const controls = tools(root,node,[centerH,centerV,crop,ratio],key=>{
        if (meta && key === "redsRatio")
            return update(layout(meta,sides.map(get),!!node.properties.redsCrop,node.properties.redsRatio,[],[],true));
        if (align()) return true;
        if (!node.properties.redsCrop && sides.some(k => get(k)<0)) {
            node.properties.redsRatio = "Free";
            return align();
        }
        return false;
    }, (axis,n) => {
        if (!meta) return;
        const [l,r,t,b] = sides.map(get);
        position(axis ? l : (l+r)*n, axis ? (t+b)*n : t);
    });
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
        const valid = !(W%32 || H%32) && [l,r,t,b].some(Boolean);
        const color = valid ? "#65e5d1" : "#ffad69";
        const f = Math.floor(get("feather_px")*get("feather_strength")/100 + .5);
        status.textContent = W+" × "+H+"  ·  "+f+" px"+(valid ? "" : "  ·  Add padding");
        if (valid && Math.max(l,r,t,b)<=0) status.textContent = W+" × "+H+" · Crop only";
        status.style.color = color;
        ctx.fillStyle = "#16434a";
        ctx.fillRect(L,T,W*s,H*s);
        if (image) ctx.drawImage(image,x,y,w*s,h*s);
        if (Math.min(l,r,t,b)<0) {
            ctx.save();
            ctx.beginPath(); ctx.rect(x,y,w*s,h*s); ctx.clip();
            ctx.beginPath(); ctx.rect(x,y,w*s,h*s); ctx.rect(L,T,W*s,H*s); ctx.clip("evenodd");
            ctx.fillStyle = "#0b0f14a8";
            ctx.fillRect(0,0,width,height);
            ctx.strokeStyle = "#ffbd7f88";
            ctx.beginPath();
            for (let i=-height;i<width;i+=7) {ctx.moveTo(i,0);ctx.lineTo(i+height,height);}
            ctx.stroke();
            ctx.restore();
        }
        ctx.save();
        ctx.beginPath(); ctx.rect(x,y,w*s,h*s); ctx.clip();
        ctx.beginPath(); ctx.rect(L,T,W*s,H*s); ctx.clip();
        if (f) for (const [i,margin] of [l,r,t,b].entries()) {
            if (margin<=0) continue;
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
    function movable(x,y) {
        return box && x >= box.x && x <= box.x + meta.width * box.scale &&
            y >= box.y && y <= box.y + meta.height * box.scale && (node.properties.redsCrop || sides.some(get));
    }
    canvas.onpointerdown = e => {
        if (!box || e.button > 1) return;
        const [x,y] = point(e), edges = hit(x,y);
        if (e.button === 0 && edges.length) drag = {...box, edges, margins:sides.map(get)};
        else if (e.button === 0 && movable(x,y))
            move = {x,y,scale:box.scale,left:get("left"),top:get("top")};
        else pan = [x-offsetX,y-offsetY];
        canvas.setPointerCapture(e.pointerId);
        e.preventDefault();
    };
    canvas.onpointermove = e => {
        const [x,y] = point(e);
        if (move) {
            canvas.style.cursor = "grabbing";
            position(move.left+(x-move.x)/move.scale, move.top+(y-move.y)/move.scale);
            return;
        }
        if (pan) {
            offsetX = x-pan[0]; offsetY = y-pan[1];
            canvas.style.cursor = "grabbing"; draw(); return;
        }
        const edges = drag?.edges ?? hit(x,y);
        canvas.style.cursor = edges.length===2 ? (["lefttop","rightbottom"].includes(edges.join(""))?"nwse-resize":"nesw-resize")
            : edges.length ? (sides.indexOf(edges[0])<2?"ew-resize":"ns-resize") : movable(x,y) ? "grab" : "default";
        if (!drag) return;
        const dx = (x-drag.x)/drag.scale, dy = (y-drag.y)/drag.scale;
        const values = [-dx,dx-meta.width,-dy,dy-meta.height];
        const next = drag.margins.slice();
        const ids = edges.map(edge=>sides.indexOf(edge));
        for (const i of ids) next[i] = values[i];
        update(arrange(next,ids));
    };
    canvas.onlostpointercapture = () => { drag = pan = move = null; draw(); };
    snap.onclick = () => align();
    reset.onclick = () => align(true);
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
            const initial = !meta;
            meta = {width:value("Width"),height:value("Height"),frames:value("Frames"),fps:value("Fps")};
            if (initial && !align()) {
                node.properties.redsRatio = "Free";
                controls.refresh();
                align();
            }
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
        controls.refresh();
        drag = pan = move = null;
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
            // Older empty nodes can still carry the previous 320 px default.
            if (!source.value && sides.map(get).join(",") === "0,320,0,0") {
                widget("right").value = 0;
            }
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
        const i = sides.indexOf(key);
        w.callback = function(...args) {
            if (meta && i >= 0) {
                update(arrange(sides.map(get),[i]));
                args[0] = w.value;
            }
            old?.apply(this,args);
            draw();
        };
    }
    root.onpointerdown = e => e.stopPropagation();
    const dom = node.addDOMWidget("outpaint_editor","reds_canvas",root,{serialize:false,hideOnZoom:false});
    dom.computeSize = width => [width,361];
    node.widgets.splice(node.widgets.indexOf(dom),1);
    node.widgets.splice(1,0,dom);
    const resize = new ResizeObserver(draw);
    resize.observe(canvas);
    mountPreview(node);
    const dividers = groupWidgets(node);
    // Older layouts share one separator between optimizations and preview.
    const slot = node.widgets.indexOf(widget("sliding_window"));
    const configure = node.configure;
    node.configure = function(info, ...args) {
        const values = info?.widgets_values;
        if (slot > 0 && Array.isArray(values)) {
            const saved = values.slice();
            if (typeof saved[slot-1] === "boolean") {
                // Early 1.1 workflows had no separator before Sliding Window.
                saved.splice(slot-1, 0, null);
            }
            if (["TAEH3", "Latent RGB"].includes(saved[slot+1])) {
                // 1.0 already had the separator before Live Preview.
                saved.splice(slot, 0, false, 124, 39, 4, 22, "pyramid", null);
            } else if (typeof saved[slot+4] === "boolean" &&
                       ["TAEH3", "Latent RGB"].includes(saved[slot+5])) {
                saved.splice(slot+3, 0, 4, 22, "pyramid");
            }
            info = {...info, widgets_values:saved};
        }
        return configure.call(this, info, ...args);
    };
    const budget = widget("token_budget");
    const configuredBudget = node.onConfigure;
    node.onConfigure = function(...args) {
        configuredBudget?.apply(this,args);
        if (budget) {
            const opts = data.input.optional.token_budget[1];
            const value = Number(budget.value);
            budget.value = value >= opts.min ? Math.min(value, opts.max) : opts.default;
        }
    };
    const disposeDownloads = mountDownloads(node,root,dom);
    const removed = node.onRemoved;
    node.onRemoved = function(...args) {
        ++serial; controller?.abort(); clearTimeout(request); image?.close();
        disposeDownloads();
        controls.dispose();
        resize.disconnect(); removed?.apply(this,args);
    };
    refresh();
    setupModes(node,root,setSocketTips,dividers);
    draw();
}

app.registerExtension({
    name:"reds.minimax.outpaint",
    async beforeRegisterNodeDef(type, data) {
        if (data.name !== "Red'sMiniMaxOutpaint") return;
        const created = type.prototype.onNodeCreated;
        type.prototype.onNodeCreated = function(...args) { created?.apply(this,args); editor(this, data); };
    }
});
