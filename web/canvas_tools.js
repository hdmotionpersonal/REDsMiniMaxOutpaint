const presets = ["Free","1x1","4x3","16x9","21x9","3x4","9x16","9x21"];
const bound = (x, low, high) => Math.max(low, Math.min(high, Math.round(x)));
const valid = s => /^[1-9]\d{0,3}x[1-9]\d{0,3}$/.test(s);

export function layout(meta, values, crop, ratio, edges = [], placement = [], preset = false) {
    const sizes = [meta.width, meta.height];
    const margins = values.map(v => bound(v || 0, crop || !edges.length ? -8192 : 0, 8192));
    const wanted = sizes.map((s,i) => s + margins[i*2] + margins[i*2+1]);
    const low = sizes.map(s => Math.max(1, Math.ceil((crop ? s-16384 : s)/32)));
    const high = sizes.map(s => Math.floor((s+16384)/32));
    let cells = wanted.map((n,i) => bound((edges.length ? n : Math.ceil(n/32)*32)/32, low[i], high[i]));
    if (valid(ratio)) {
        const [a,b] = ratio.split("x").map(Number);
        const aspect = a/b;
        const source = sizes.map(n => Math.ceil(n/32));
        const fit = preset || (!edges.length && !placement.length &&
            (wanted.some((n,i) => n < low[i]*32) || margins.every(n => !n)));
        if (fit) {
            // Start fresh on preset changes. Keep the limiting source axis.
            cells = source;
            const grow = cells[0] < cells[1]*aspect ? 0 : 1;
            cells[grow] = Math.max(source[grow], Math.round(grow ? cells[0]/aspect : cells[1]*aspect));
            if (cells.some((n,i) => n > high[i])) return null;
        } else if (edges.length) {
            // The edited edge drives the size. Round only its companion axis.
            const driver = edges.length === 1 ? edges[0] >> 1 :
                (wanted[0] >= wanted[1]*aspect ? 0 : 1);
            const other = 1-driver;
            const factor = driver ? aspect : 1/aspect;
            const min = Math.max(low[driver], Math.round(low[other]/factor));
            const max = Math.min(high[driver], Math.round(high[other]/factor));
            if (min > max) return null;
            cells[driver] = bound(cells[driver],min,max);
            cells[other] = bound(cells[driver]*factor,low[other],high[other]);
        }
    }
    return sizes.flatMap((size,i) => {
        const total = cells[i]*32 - size;
        // Always keep at least one source pixel inside the canvas.
        const floor = crop ? Math.max(-8192,1-size) : 0;
        const first = 2*i;
        let offset = margins[first];
        if (placement[i] != null) offset = placement[i];
        else if (preset && valid(ratio)) offset = total/2;
        else if (edges.includes(first)) offset = total - margins[first+1];
        else if (!edges.includes(first+1) && valid(ratio))
            offset += (cells[i]*32-wanted[i])/2;
        const start = bound(offset, Math.max(floor,total-8192), Math.min(8192,total-floor));
        return [start,total-start];
    });
}

function icon(w,h,inside="") {
    return `<svg width="26" height="20" viewBox="0 0 32 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><rect x="${16-w/2}" y="${12-h/2}" width="${w}" height="${h}" stroke-dasharray="3 2"/>${inside}</svg>`;
}
function ratioIcon(label) {
    const [a,b] = valid(label) ? label.split("x").map(Number) : [1,1];
    const k = Math.min(28/a,20/b);
    return icon(Math.max(2,a*k),Math.max(2,b*k));
}
const alignIcon = (vertical,n) => icon(vertical?16:28,vertical?22:16,
    `<rect x="${vertical?10:10+12*(n-.5)}" y="${vertical?6+6*(n-.5):6}" width="12" height="12"/>`);

export function tools(root,node,buttons,apply,place) {
    const [horizontal,vertical,crop,ratio] = buttons;
    node.properties ??= {};
    const props = () => node.properties;
    const menu = document.createElement("div");
    root.style.position = "relative";
    menu.style.cssText = "position:absolute;display:none;z-index:20;padding:4px;max-height:224px;overflow:auto;overscroll-behavior:contain;background:#7bcec5;border-radius:7px;box-shadow:0 4px 14px #0008;color:#102129";
    root.append(menu);
    menu.onwheel = e => e.stopPropagation();
    let timer, owner;
    function close() {
        clearTimeout(timer);
        menu.style.display = "none";
        owner?.setAttribute("aria-expanded","false");
        owner = null;
    }
    function outside(e) { if (!menu.contains(e.target) && !owner?.contains(e.target)) close(); }
    document.addEventListener("pointerdown",outside,true);
    function open(button) {
        close();
        owner = button;
        button.setAttribute("aria-expanded","true");
        menu.replaceChildren();
        menu.style.display = "block";
        const box = button.getBoundingClientRect(), parent = root.getBoundingClientRect();
        const scale = root.offsetWidth/parent.width;
        menu.style.left = Math.max(0,Math.min(root.offsetWidth-156,(box.left-parent.left)*scale))+"px";
        menu.style.top = (box.bottom-parent.top)*scale+3+"px";
        menu.scrollTop = 0;
    }
    function option(svg,label,action,selected=false) {
        const b = document.createElement("button");
        b.type = "button";
        b.style.cssText = "display:flex;align-items:center;gap:9px;width:100%;height:29px;border:none;border-radius:4px;color:#102129;font:600 12px system-ui;white-space:nowrap;cursor:pointer;padding:0 9px";
        b.innerHTML = svg;
        b.append(document.createTextNode(label));
        b.onmouseenter = () => b.style.background = "#ffffff80";
        b.onmouseleave = () => b.style.background = selected ? "#ffffff50" : "transparent";
        b.onmouseleave();
        b.onclick = () => { close(); action(); };
        menu.append(b);
    }
    function refresh() {
        for (const w of node.widgets) {
            const i = ["left","right","top","bottom"].indexOf(w.name);
            if (i < 0) continue;
            const step = 32;
            Object.assign(w.options, {step:step*10,step2:step});
        }
        const active = !!props().redsCrop;
        crop.setAttribute("aria-pressed",String(active));
        crop.style.background = active ? "#ffb568" : "#65e5d1";
        crop.title = active ? "Cropping on. Click to fit the entire source." : "Allow cropping beyond the canvas edges";
        const label = valid(props().redsRatio) ? props().redsRatio : "Free";
        ratio.innerHTML = ratioIcon(label);
        ratio.append(document.createTextNode(label+" ▾"));
    }
    function change(key,value) {
        const old = props()[key];
        props()[key] = value;
        if (apply(key) === false) {
            props()[key] = old;
            alert("This ratio cannot fit the 32 px grid within the padding limits.");
        }
        refresh();
        node.graph?.change();
    }
    for (const button of buttons) {
        button.style.cssText += ";display:flex;align-items:center;justify-content:center;gap:4px;height:26px;padding:3px 5px;touch-action:none;user-select:none";
        button.oncontextmenu = e => e.preventDefault();
    }
    [horizontal,vertical].forEach((button,axis) => {
        const names = axis ? ["Top","Center","Bottom"] : ["Left","Center","Right"];
        const choose = n => { place(axis,n); node.graph?.change(); };
        button.innerHTML = alignIcon(axis,.5);
        button.title = "Center "+(axis?"vertically":"horizontally")+". Hold for alignment options.";
        function show() {
            open(button);
            names.forEach((name,i)=>option(alignIcon(axis,i/2),name,()=>choose(i/2)));
        }
        button.onpointerdown = e => {
            if (e.button !== 0) return;
            close();
            button.setPointerCapture(e.pointerId);
            timer = setTimeout(show,350);
        };
        button.onpointerup = e => {
            clearTimeout(timer);
            if (owner === button) {
                const item = document.elementFromPoint(e.clientX,e.clientY)?.closest("button");
                if (menu.contains(item)) item.click();
            } else if (e.button === 0) choose(.5);
        };
        button.onpointercancel = close;
        button.onclick = e => { if (!e.detail && !e.pointerType) show(); };
    });
    crop.innerHTML = icon(18,18,'<path d="M2 5h14v14H2z M2 11l7 7 M2 6l5 5 M2 16l3 3"/>');
    crop.onclick = () => change("redsCrop",!props().redsCrop);
    ratio.style.cssText += ";max-width:112px;overflow:hidden";
    ratio.title = "Canvas aspect ratio";
    const storage = "reds.outpaint.ratios";
    function list() {
        let extra = [];
        try { extra = JSON.parse(localStorage.getItem(storage) || "[]"); } catch {}
        return [...new Set([...presets,...(Array.isArray(extra)?extra:[]).filter(valid),
            ...(valid(props().redsRatio)?[props().redsRatio]:[])])];
    }
    ratio.onclick = () => {
        if (owner === ratio) return close();
        open(ratio);
        for (const label of list()) option(ratioIcon(label),label,()=>change("redsRatio",label),
            label === (props().redsRatio || "Free"));
        option("", "+ Add custom", () => {
            const input = prompt("Enter a width and height ratio, for example 5:4");
            if (!input) return;
            const label = input.replace(/\s/g,"").replace(/[:X×]/,"x");
            if (!valid(label)) return alert("Use two positive whole numbers up to 9999, for example 5:4.");
            try { localStorage.setItem(storage,JSON.stringify([...new Set([...list().slice(presets.length),label])])); } catch {}
            change("redsRatio",label);
        });
    };
    root.addEventListener("keydown",e=>{ if(e.key==="Escape") close(); });
    refresh();
    return {refresh,dispose(){close();document.removeEventListener("pointerdown",outside,true);}};
}
