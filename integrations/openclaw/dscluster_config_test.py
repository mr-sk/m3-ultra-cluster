"""Offline checks for dscluster_config.py (points openclaw's qwen-local agent at the cluster).
usage: python3 integrations/openclaw/dscluster_config_test.py
"""
import copy, importlib.util, json, os, stat, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "dscluster_config.py")
spec = importlib.util.spec_from_file_location("dscluster_config", SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

SECRET = "sk-ant-PLACEHOLDER-not-a-real-key"
QWEN = "mlx/mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit"


def cfg():
    """Shaped like purple's ~/.openclaw/openclaw.json (values made up)."""
    mlx_model = {"id": "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit", "name": "Qwen", "reasoning": False,
                 "input": ["text"], "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                 "contextWindow": 131072, "maxTokens": 16384, "compat": {"maxTokensField": "max_tokens"},
                 "api": "openai-completions"}
    return {
        "env": {"vars": {"ANTHROPIC_API_KEY": SECRET}},
        "auth": {"profiles": {"anthropic:manual": {"provider": "anthropic", "mode": "api_key"}}},
        "models": {"providers": {"mlx": {"baseUrl": "http://localhost:8080/v1", "api": "openai-completions",
                                         "authHeader": False, "models": [mlx_model]}}},
        "agents": {
            "defaults": {"model": {"primary": "anthropic/claude-opus-4-6"}, "maxConcurrent": 4},
            "list": [
                {"id": "qwen-local", "name": "lil-sis", "workspace": "/w/q", "model": {"primary": QWEN},
                 "skills": ["a"], "identity": {"name": "lil-sis"}, "tools": {"allow": ["exec"]}},
                {"id": "bookshelf", "name": "b", "workspace": "/w/b",
                 "model": {"primary": "anthropic/claude-haiku-4-5-20251001"}, "tools": {"allow": ["read"]}},
                {"id": "askthelyrics", "workspace": "/w/a", "model": "anthropic/claude-sonnet-4-6"},
            ],
        },
    }


def profiles():
    return {"version": 1, "profiles": {
        "anthropic:manual": {"type": "token", "provider": "anthropic", "token": SECRET},
        "local:noauth": {"type": "token", "provider": "local", "token": "no-key-needed"},
        "mlx:noauth": {"type": "token", "provider": "mlx", "token": "no-key-needed"}}}


def agent(c, aid):
    return next(a for a in c["agents"]["list"] if a["id"] == aid)


def test_provider_added_like_mlx():
    c = m.add_provider(cfg())
    p = c["models"]["providers"]["dscluster"]
    assert p["baseUrl"] == "http://localhost:8090/v1", p
    assert p["api"] == "openai-completions" and p["authHeader"] is False
    mod = p["models"][0]
    assert mod["id"] == "deepseek-v4-flash" and mod["contextWindow"] == 65536, mod
    assert mod["maxTokens"] == 16384 and mod["reasoning"] is False
    assert set(mod) == set(cfg()["models"]["providers"]["mlx"]["models"][0]), set(mod)
    assert c["models"]["providers"]["mlx"] == cfg()["models"]["providers"]["mlx"]


def test_apply_twice_is_a_no_op():
    once = m.add_provider(cfg())
    assert m.add_provider(copy.deepcopy(once)) == once
    r1 = m.repoint_agent(copy.deepcopy(once))
    assert m.repoint_agent(copy.deepcopy(r1)) == r1
    a1 = m.add_auth_profile(profiles())
    assert m.add_auth_profile(copy.deepcopy(a1)) == a1


def test_only_qwen_local_changes():
    before = m.add_provider(cfg())
    after = m.repoint_agent(copy.deepcopy(before))
    for aid in ("bookshelf", "askthelyrics"):
        assert agent(after, aid) == agent(before, aid), aid
    assert after["agents"]["defaults"] == before["agents"]["defaults"]
    assert after["env"] == before["env"] and after["auth"] == before["auth"]
    assert after["models"] == before["models"]


def test_agent_gets_model_and_temperature():
    c = m.repoint_agent(m.add_provider(cfg()))
    a = agent(c, "qwen-local")
    assert a["model"] == {"primary": "dscluster/deepseek-v4-flash"}, a["model"]
    assert a["params"]["temperature"] == 1.0, a.get("params")
    old = agent(cfg(), "qwen-local")
    for k in ("tools", "workspace", "identity", "skills", "name"):
        assert a[k] == old[k], k
    assert "fallbacks" not in a["model"]


def test_unknown_model_ref_refused():
    for bad in (cfg(), m.add_provider(cfg())):
        ref = "dscluster/deepseek-v4-flash" if "dscluster" not in bad["models"]["providers"] else "dscluster/deepsek-v4-flash"
        try:
            m.repoint_agent(bad, model_ref=ref)
        except ValueError:
            continue
        raise AssertionError("accepted unresolvable model ref %s" % ref)
    try:
        m.repoint_agent(m.add_provider(cfg()), agent_id="no-such-agent")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a missing agent")


def test_auth_profile_added_others_untouched():
    before = profiles()
    after = m.add_auth_profile(copy.deepcopy(before))
    assert after["profiles"]["dscluster:noauth"] == {"type": "token", "provider": "dscluster",
                                                     "token": "no-key-needed"}
    for k in ("anthropic:manual", "local:noauth", "mlx:noauth"):
        assert after["profiles"][k] == before["profiles"][k], k
    assert after["version"] == 1


def write_dir():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "agents/qwen-local/agent"))
    with open(os.path.join(d, "openclaw.json"), "w") as f:
        json.dump(cfg(), f)
    auth = os.path.join(d, "agents/qwen-local/agent/auth-profiles.json")
    with open(auth, "w") as f:
        json.dump(profiles(), f)
    os.chmod(auth, 0o600)
    return d, auth


def run(*args):
    return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)


def test_apply_keeps_mode_600_and_writes_valid_json():
    d, auth = write_dir()
    r = run("--apply", "--openclaw-dir", d)
    assert r.returncode == 0 and r.stdout.strip().endswith("applied"), (r.returncode, r.stdout, r.stderr)
    assert stat.S_IMODE(os.stat(auth).st_mode) == 0o600, oct(os.stat(auth).st_mode)
    c = json.load(open(os.path.join(d, "openclaw.json")))
    p = json.load(open(auth))
    assert agent(c, "qwen-local")["model"]["primary"] == "dscluster/deepseek-v4-flash"
    assert "dscluster:noauth" in p["profiles"] and p["profiles"]["anthropic:manual"]["token"] == SECRET
    r2 = run("--apply", "--openclaw-dir", d)
    assert r2.returncode == 0 and r2.stdout.strip().endswith("already applied"), r2.stdout


def test_check_prints_no_secret_values():
    d, auth = write_dir()
    before = open(os.path.join(d, "openclaw.json")).read()
    r = run("--check", "--openclaw-dir", d)
    assert r.returncode == 0, r.stderr
    assert SECRET not in r.stdout + r.stderr
    assert "models.providers.dscluster" in r.stdout, r.stdout
    assert "auth-profiles.json: profiles.dscluster:noauth" in r.stdout, r.stdout
    assert open(os.path.join(d, "openclaw.json")).read() == before  # --check never writes


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for n, f in tests:
        try:
            f()
            print("ok  ", n)
        except Exception as e:
            failed += 1
            print("FAIL", n, type(e).__name__, e)
    print("%d/%d passed" % (len(tests) - failed, len(tests)))
    sys.exit(1 if failed else 0)
