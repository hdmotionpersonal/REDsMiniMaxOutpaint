import { api } from "../../scripts/api.js";

const labels = {
    model: "H3 model", text_encoder: "Text encoder", video_vae: "Video VAE",
    lora: "ReFrame LoRA", turbo_lora: "Turbo LoRA", taeh3: "TAEH3 · optional"
};

export function mountDownloads(node, root, dom) {
    const panel = document.createElement("div");
    panel.style.cssText = "display:none;background:#242224;border-radius:6px;padding:6px 8px;box-sizing:border-box;flex:none";
    root.insertBefore(panel, root.querySelector(".reds-tools"));
    const pending = new Map();
    let timer, removed = false, height = 0, generation = 0;

    function resize(count) {
        const next = count ? 38 + 42*count : 0;
        if (height === next) return;
        height = next;
        panel.style.display = count ? "block" : "none";
        dom.computeSize = width => [width,361+height];
        node.setSize([node.size[0],node.computeSize()[1]]);
        node.setDirtyCanvas(true,true);
    }

    function selectInstalled(item) {
        const w = node.widgets.find(w => w.name === item.key);
        if (!w || !pending.has(item.key)) return;
        const values = w.options?.values;
        if (Array.isArray(values) && !values.includes(item.path)) w.options.values = [...values,item.path];
        if (w.value === pending.get(item.key)) {
            w.value = item.path;
            w.callback?.(w.value);
            node.graph?.change();
        }
        pending.delete(item.key);
    }

    async function refresh() {
        clearTimeout(timer);
        const id = ++generation;
        try {
            const response = await api.fetchApi("/reds_outpaint/models",{cache:"no-store"});
            if (!response.ok) throw Error("Model inventory unavailable");
            const items = await response.json();
            if (removed || id !== generation) return;
            const external = node.inputs.some(i => i.name === "external_model" && i.link != null);
            const missing = items.filter(item => !item.path && !(external && item.key === "model"));
            for (const item of items) if (item.path) selectInstalled(item);
            const title = document.createElement("div");
            title.style.cssText = "height:20px;color:#ffbd7f;font-weight:600";
            title.textContent = "Missing model files";
            panel.replaceChildren(title);
            let busy = false;
            for (const item of missing) {
                const row = document.createElement("div");
                row.style.cssText = "height:42px;display:flex;gap:8px;align-items:center";
                const info = document.createElement("div");
                info.style.cssText = "min-width:0;flex:1";
                const name = document.createElement("div");
                name.style.cssText = "white-space:nowrap;text-overflow:ellipsis;overflow:hidden;font-size:11px";
                name.textContent = item.name;
                name.title = "models/"+item.folder+"/"+item.name;
                const detail = document.createElement("div");
                const size = item.size >= 1e9 ? (item.size/1e9).toFixed(2)+" GB" : (item.size/1e6).toFixed(1)+" MB";
                detail.textContent = labels[item.key]+" · "+size+(item.error ? " · Download failed" : "");
                detail.title = item.error || name.title;
                detail.style.color = item.error ? "#ff978b" : "#a9c0c4";
                info.append(detail,name);
                const button = document.createElement("button");
                button.type = "button";
                button.style.cssText = "background:#65e5d1;color:#102129;border:0;border-radius:5px;padding:5px 8px;width:88px;font:600 12px system-ui;cursor:pointer";
                button.disabled = !!item.queued || item.progress != null;
                busy ||= button.disabled;
                button.textContent = item.queued ? "Queued" : item.progress != null ? item.progress+"%" : item.error ? "Retry" : "Download";
                button.title = item.error || "Download from Hugging Face to models/"+item.folder;
                button.onclick = async () => {
                    button.disabled = true;
                    button.textContent = "Queued";
                    pending.set(item.key,node.widgets.find(w=>w.name===item.key)?.value);
                    try {
                        const result = await api.fetchApi("/reds_outpaint/models/"+item.key,{
                            method:"POST",headers:{"Content-Type":"application/json"},body:"{}"
                        });
                        if (!result.ok) throw Error("Download request failed");
                        if (!removed) refresh();
                    } catch (error) {
                        button.disabled = false;
                        button.textContent = "Retry";
                        button.title = error.message;
                    }
                };
                row.append(info,button);
                panel.append(row);
            }
            resize(missing.length);
            if (missing.length) timer = setTimeout(refresh,busy ? 1500 : 15000);
        } catch (error) {
            if (!removed && id === generation) {
                console.warn("H3 model inventory",error);
                timer = setTimeout(refresh,15000);
            }
        }
    }
    refresh();
    const previous = node.onConnectionsChange;
    node.onConnectionsChange = function(type, slot, ...args) {
        const result = previous?.call(this, type, slot, ...args);
        if (type === 1 && this.inputs[slot]?.name === "external_model") queueMicrotask(refresh);
        return result;
    };
    return () => { removed = true; clearTimeout(timer); };
}
