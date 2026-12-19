"""Zero-dependency ComfyUI client. The default operation only prints JSON."""
import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

NODE = "MiniMaxH3VideoOutpaint"


def build(inputs, refs):
    graph = {
        "1": {"class_type": NODE, "inputs": dict(inputs)},
        "2": {"class_type": "SaveVideo", "inputs": {
            "video": ["1", 0], "filename_prefix": "video/outpaint",
            "format": "auto", "format.codec": "auto", "codec": "auto"}},
    }
    for i, name in enumerate(refs, 1):
        uid = str(i+2)
        graph[uid] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph["1"]["inputs"][f"ref_image_{i}"] = [uid, 0]
    return {"prompt": graph}


def request(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            return json.load(res)
    except urllib.error.HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}: {exc.read(2048).decode(errors='replace')}") from exc


def status(server, uid):
    if not uid or not all(c.isalnum() or c in "-_" for c in uid):
        raise ValueError("Invalid prompt ID")
    item = request(server + "/history/" + uid).get(uid)
    if not item:
        return {"status": "unknown_or_pending", "prompt_id": uid}
    state = item.get("status", {})
    result = {"status": state.get("status_str", "unknown"), "prompt_id": uid}
    for event, info in state.get("messages", []):
        if event in ("execution_error", "execution_interrupted"):
            result["error"] = info.get("exception_message", event)
    result["files"] = [f for group in item.get("outputs", {}).get("2", {}).values()
                       if isinstance(group, list) for f in group
                       if isinstance(f, dict) and "filename" in f]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?")
    parser.add_argument("canvas", nargs="?")
    parser.add_argument("--server", default="http://127.0.0.1:8188")
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--ref", action="append", default=[])
    parser.add_argument("--set", dest="options", action="append", default=[], metavar="KEY=VALUE")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--submit", action="store_true")
    mode.add_argument("--status", metavar="PROMPT_ID")
    args = parser.parse_args(argv)
    base = args.server.rstrip("/")
    if urllib.parse.urlsplit(base).scheme not in ("http", "https"):
        raise ValueError("Expected an HTTP(S) ComfyUI server")
    if args.status:
        return status(base, args.status)
    if not args.source or not args.canvas or len(args.ref) > 3:
        raise ValueError("Supply source, canvas and up to three --ref files")
    inputs = {"source_file": args.source, "canvas": args.canvas}
    for key in ("prompt", "seed"):
        if getattr(args, key) is not None:
            inputs[key] = getattr(args, key)
    options = {}
    for pair in args.options:
        key, sep, value = pair.partition("=")
        if not key or not sep or not value or key in options:
            raise ValueError("Use one --set KEY=VALUE per option")
        try:
            options[key] = json.loads(value)
        except ValueError:
            options[key] = value
    if options:
        inputs["options"] = json.dumps(options, separators=(",", ":"), allow_nan=False)
    body = build(inputs, args.ref)
    if args.check or args.submit:
        summary = request(base + "/reds_outpaint/plan", inputs)
        if not isinstance(summary, dict) or "canvas" not in summary or "error" in summary:
            raise ValueError(f"Preflight failed: {summary}")
        if args.submit:
            return request(base + "/prompt", body)
        return summary
    return body


if __name__ == "__main__":
    try:
        print(json.dumps(main(), separators=(",", ":")))
    except (OSError, ValueError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        sys.exit(1)
