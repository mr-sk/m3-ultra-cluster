"""Point openclaw's qwen-local (lil-sis) agent at the DeepSeek cluster on :8090.

Makes three changes, each idempotent:
  openclaw.json         models.providers.dscluster (shaped like the mlx provider)
                        agents.list[qwen-local].model.primary + params.temperature
  agents/qwen-local/agent/auth-profiles.json   profiles["dscluster:noauth"]
Nothing else is touched. The agent is repointed only if its model ref resolves to a configured
provider model: an unresolvable ref would make openclaw run the job on its default (paid) model.

usage: python3 dscluster_config.py --check | --apply [--openclaw-dir ~/.openclaw]
  --check  lists the key paths that would change (never values) and writes nothing
  --apply  writes both files atomically, keeping each file's mode; prints applied / already applied
Runs on the macOS system python (3.9): standard library only.
"""
import argparse, copy, json, os, sys, tempfile

PROVIDER = "dscluster"
MODEL_ID = "deepseek-v4-flash"
MODEL_REF = PROVIDER + "/" + MODEL_ID
PROVIDER_ENTRY = {
    "baseUrl": "http://localhost:8090/v1",
    "api": "openai-completions",
    "authHeader": False,
    "models": [{
        "id": MODEL_ID,
        "name": "DeepSeek-V4-Flash (2x M3 Ultra cluster)",
        "reasoning": False,
        "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": 65536,  # tested size; the server's prompt-lookup decoding stays on below 64k
        "maxTokens": 16384,
        "compat": {"maxTokensField": "max_tokens"},
        "api": "openai-completions",
    }],
}
AUTH_KEY = PROVIDER + ":noauth"
AUTH_ENTRY = {"type": "token", "provider": PROVIDER, "token": "no-key-needed"}


def add_provider(cfg):
    cfg.setdefault("models", {}).setdefault("providers", {})[PROVIDER] = copy.deepcopy(PROVIDER_ENTRY)
    return cfg


def resolves(cfg, model_ref):
    provider, _, model_id = model_ref.partition("/")
    p = cfg.get("models", {}).get("providers", {}).get(provider)
    return bool(p and model_id and any(m.get("id") == model_id for m in p.get("models", [])))


def repoint_agent(cfg, agent_id="qwen-local", model_ref=MODEL_REF, temperature=1.0):
    if not resolves(cfg, model_ref):
        raise ValueError("model ref %r does not name a configured provider model" % model_ref)
    agents = [a for a in cfg.get("agents", {}).get("list", []) if a.get("id") == agent_id]
    if len(agents) != 1:
        raise ValueError("expected one agent %r, found %d" % (agent_id, len(agents)))
    a = agents[0]
    a["model"] = {"primary": model_ref}
    a.setdefault("params", {})["temperature"] = temperature
    return cfg


def add_auth_profile(profiles):
    profiles.setdefault("profiles", {})[AUTH_KEY] = dict(AUTH_ENTRY)
    return profiles


def changed_paths(old, new, prefix=""):
    """Key paths whose values differ. Lists of dicts with an id are keyed by that id."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in list(old) + [k for k in new if k not in old]:
            p = prefix + "." + k if prefix else k
            if k not in old or k not in new:
                out.append(p)
            else:
                out += changed_paths(old[k], new[k], p)
        return out
    if (isinstance(old, list) and isinstance(new, list) and len(old) == len(new)
            and all(isinstance(x, dict) and "id" in x for x in old + new)):
        out = []
        for a, b in zip(old, new):
            out += changed_paths(a, b, "%s[%s]" % (prefix, a["id"]) if a["id"] == b["id"] else prefix)
        return out
    return [] if old == new else [prefix]


def write_json_atomic(path, data):
    mode = os.stat(path).st_mode & 0o777
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-dscluster-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    with open(path) as f:
        if json.load(f) != data:
            raise RuntimeError("re-read of %s does not match what was written" % path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--apply", action="store_true")
    ap.add_argument("--openclaw-dir", default=os.path.expanduser("~/.openclaw"))
    args = ap.parse_args(argv)

    cfg_path = os.path.join(args.openclaw_dir, "openclaw.json")
    auth_path = os.path.join(args.openclaw_dir, "agents/qwen-local/agent/auth-profiles.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    with open(auth_path) as f:
        auth = json.load(f)
    new_cfg = repoint_agent(add_provider(copy.deepcopy(cfg)))
    new_auth = add_auth_profile(copy.deepcopy(auth))
    diffs = (["openclaw.json: " + p for p in changed_paths(cfg, new_cfg)]
             + ["auth-profiles.json: " + p for p in changed_paths(auth, new_auth)])

    if args.check:
        print("\n".join(diffs) if diffs else "no changes (already applied)")
        return 0
    if not diffs:
        print("already applied")
        return 0
    if new_cfg != cfg:
        write_json_atomic(cfg_path, new_cfg)
    if new_auth != auth:
        write_json_atomic(auth_path, new_auth)
    for p in diffs:
        print("changed", p)
    print("applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
