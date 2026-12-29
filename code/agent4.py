"""agent4.py - language-model task planning on a table-top text simulator, first-pass check (S-infer).

    python p4/agent4.py --model saycan      # saycan code_as_policies inner_monologue llm_task_planning multi_robot
Language model: Qwen2.5-7B-Instruct (public weights, no training here), greedy decoding. Simulator (written here): 5 coloured blocks,
3 coloured bowls, skills pick(block) and place(target); a skill whose conditions do not hold does nothing. 60 generated tasks (put one,
stack two, tower of three, sort into bowls). Metric: success rate (goal state reached). Reference: random feasible skills with the same
number of steps. Pass: success rate above the reference + 0.2 and the same replies in a repeated run of 5 tasks.
Compact re-implementations of the main idea of each paper, not the authors' code or prompts.
"""
import argparse
import ast
import json
import re

import numpy as np

from p4common import clean_hf, gpu_note, guarded, finish, make_run, seed

NOTES = {
    "saycan": "SayCan (Ahn et al. 2022): next skill = language model likelihood x feasibility of the skill. Workshop: feasibility from the "
              "simulator instead of a learned value function",
    "code_as_policies": "Code as Policies (Liang et al. 2023): the model writes a Python program over the skill interface; checked "
                        "against a list of allowed syntax before it runs",
    "inner_monologue": "Inner Monologue (Huang et al. 2022): closed loop with textual feedback on success and scene; 20 % of the skills "
                       "fail at random",
    "llm_task_planning": "LLM task planning (Huang et al. 2022, zero-shot planners): one complete plan, free text mapped to the closest "
                         "admissible skill, no feedback",
    "multi_robot": "Multi-robot coordination by dialogue (RoCo, Mandi et al. 2023, simplified): two robots with separate reach take turns, "
                   "blocks pass over a shared middle zone",
}
MID = "Qwen/Qwen2.5-7B-Instruct"
COL, BOWL = ["red", "green", "blue", "yellow", "purple"], ["red bowl", "green bowl", "blue bowl"]


class Table:
    """on[block] = 'table' | bowl | block | 'middle'"""
    def __init__(self, g, robots=1, fail=0.0):
        self.b = [c + " block" for c in COL]
        self.on, self.held = {b: "table" for b in self.b}, {r: None for r in range(robots)}
        self.g, self.fail, self.robots = g, fail, robots
        side = g.permutation([0, 0, 1, 1, 0])
        self.side = {b: int(s) for b, s in zip(self.b, side)}                                             # which robot reaches the block
        self.side.update({BOWL[0]: 0, BOWL[1]: 1, BOWL[2]: int(g.integers(2))})

    def clear(self, x):
        return x not in self.on.values() and x not in self.held.values()

    def reach(self, r, x):
        if self.robots == 1 or x == "middle":
            return True
        while x in self.on and self.on[x] not in ("table", "middle"):
            x = self.on[x]
        return (x in self.on and self.on[x] == "middle") or self.side.get(x, r) == r

    def can(self, a, r=0):
        v, x = a
        if v == "done":
            return True
        if v == "pick":
            return self.held[r] is None and x in self.on and self.clear(x) and self.on[x] is not None and self.reach(r, x)
        h = self.held[r]
        if h is None or x == h:
            return False
        if x == "table":
            return True
        if x == "middle":
            return self.robots > 1
        return (x in BOWL or (x in self.on and self.on[x] is not None and self.clear(x))) and self.reach(r, x)

    def do(self, a, r=0):
        if not self.can(a, r) or a[0] == "done":
            return False
        if self.fail and self.g.random() < self.fail:
            return False
        if a[0] == "pick":
            self.held[r], self.on[a[1]] = a[1], None
        else:
            b, self.held[r] = self.held[r], None
            self.on[b] = a[1]
            if a[1] == "table":
                self.side[b] = r
        return True

    def skills(self):
        return [("pick", b) for b in self.b] + [("place", t) for t in self.b + BOWL + ["table"] + (["middle"] if self.robots > 1 else [])]

    def text(self):
        s = [f"the {b} is " + (f"held by robot {next(r for r, h in self.held.items() if h == b) + 1}" if o is None else
                               ("on the table" if o == "table" else "in the middle zone" if o == "middle" else
                                f"in the {o}" if o in BOWL else f"on the {o}")) for b, o in self.on.items()]
        return "; ".join(s) + "."


def tasks(n=60, robots=1, fail=0.0):
    g, out = np.random.default_rng(777), []
    for i in range(n):
        t = Table(np.random.default_rng(1000 + i), robots, fail)
        p, w = ([str(v) for v in g.permutation(k)] for k in (t.b, BOWL))
        k = i % 4
        if i % 3 == 0 and robots == 1:                                                                    # start with one block covered
            t.on[p[3]] = p[0]
        if k == 0:
            goal, s = {p[0]: w[0]}, f"Put the {p[0]} in the {w[0]}."
        elif k == 1:
            goal, s = {p[0]: p[1]}, f"Put the {p[0]} on top of the {p[1]}."
        elif k == 2:
            goal, s = {p[1]: p[2], p[0]: p[1]}, f"Build a tower: the {p[2]} at the bottom, the {p[1]} on it, and the {p[0]} at the top."
        else:
            goal = {c + " block": c + " bowl" for c in ("red", "green", "blue")}
            s = "Put the red, green and blue blocks in the bowls with the same colour."
        out.append((t, goal, s))
    return out


def solved(t, goal):
    return all(t.on[b] == x for b, x in goal.items())


RULES = ("A robot arm works on a table with coloured blocks (red, green, blue, yellow, purple) and bowls (red, green, blue). Skills: "
         "pick(X) takes a block; the arm must be empty and no other block may lie on X. place(Y) puts the held block on Y; Y is a bowl, "
         "a block with nothing on it, or the table. A block that lies on another one has to be moved to the table first.")
PLAN = "Example: Scene: the red block is on the table; the green block is on the red block. Task: Put the red block in the blue bowl.\n" \
       "1. pick(green block)\n2. place(table)\n3. pick(red block)\n4. place(blue bowl)\n5. done()"


class LLM:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.t = AutoTokenizer.from_pretrained(MID)
        self.m = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.bfloat16).to("cuda").eval()
        self.torch = torch

    def prompt(self, sys_, user):
        return self.t.apply_chat_template([{"role": "system", "content": sys_}, {"role": "user", "content": user}], tokenize=False,
                                          add_generation_prompt=True)

    def ask(self, sys_, user, n=200):
        with self.torch.no_grad():
            x = self.t(self.prompt(sys_, user), return_tensors="pt").to("cuda")
            o = self.m.generate(**x, max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None)
        return self.t.decode(o[0, x["input_ids"].shape[1]:], skip_special_tokens=True)

    def score(self, sys_, user, start, opts):
        """log-likelihood of every option after the prompt"""
        tr = self.torch
        base = self.t(self.prompt(sys_, user) + start, add_special_tokens=False)["input_ids"]
        ids = [self.t(self.prompt(sys_, user) + start + o, add_special_tokens=False)["input_ids"] for o in opts]
        n = max(map(len, ids))
        pad = self.t.pad_token_id
        x = tr.tensor([i + [pad] * (n - len(i)) for i in ids], device="cuda")
        k = tr.tensor([[1] * len(i) + [0] * (n - len(i)) for i in ids], device="cuda")
        b = len(base) - 1
        while any(i[:b] != base[:b] for i in ids):                                                         # tokens merged at the border
            b -= 1
        with tr.no_grad():
            lp = self.m(input_ids=x, attention_mask=k).logits[:, b - 1:-1].float().log_softmax(-1)
        lp = lp.gather(2, x[:, b:, None])[..., 0] * k[:, b:]
        return lp.sum(1).cpu().numpy()


def show(a):
    return f"{a[0]}({a[1] or ''})"


def parse(s, t):
    """first skill call or the closest skill in a line of text"""
    m = re.search(r"(pick|place|done)\s*\(([^)]*)\)", s, re.I)
    if m and m[1].lower() == "done":
        return ("done", None)
    if m:
        x = re.sub(r"^the ", "", m[2].strip(" '\"").lower())
        a = (m[1].lower(), "middle" if x.startswith("middle") else x)
        if a in t.skills():
            return a
    s = s.lower()
    if re.search(r"\bdone\b", s):
        return ("done", None)
    names = sorted((s.rfind(n), n) for n in t.b + BOWL + ["table", "middle"] if n in s)                    # free text: verb + named object
    if not names:
        return None
    v = "pick" if re.search(r"pick|take|grab|lift", s) else "place" if re.search(r"place|put|stack|drop|move", s) else None
    a = (v, names[-1 if v == "place" else 0][1])
    return a if a in t.skills() else None


def run_code(src, t):
    """run a generated program: only calls of the given functions, loops, conditions, literals, comparisons"""
    m = re.search(r"```(?:python)?\n(.*?)```", src, re.S)
    tree = ast.parse(m[1] if m else src)
    ok = (ast.Module, ast.Expr, ast.Call, ast.Name, ast.Load, ast.Store, ast.Constant, ast.For, ast.If, ast.Compare, ast.Eq, ast.NotEq, ast.In,
          ast.NotIn, ast.Is, ast.IsNot, ast.List, ast.Tuple, ast.Dict, ast.Assign, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not,
          ast.JoinedStr, ast.FormattedValue, ast.BinOp, ast.Add, ast.Subscript, ast.Pass, ast.Break, ast.Continue, ast.FunctionDef,
          ast.arguments, ast.arg, ast.Return, ast.Attribute, ast.comprehension, ast.ListComp)
    for n in ast.walk(tree):
        if not isinstance(n, ok):
            raise ValueError(f"syntax not allowed: {type(n).__name__}")
        if isinstance(n, ast.Attribute) and n.attr not in ("items", "keys", "values", "append", "replace"):
            raise ValueError(f"attribute not allowed: {n.attr}")
        if isinstance(n, ast.Name) and n.id.startswith("_"):
            raise ValueError("name not allowed")
        if isinstance(n, ast.FunctionDef) and n.decorator_list:
            raise ValueError("decorator not allowed")
    cnt = [0]

    def act(v):
        def f(x):
            cnt[0] += 1
            if cnt[0] > 40:
                raise ValueError("too many skill calls")
            return t.do((v, str(x).lower().removeprefix("the ")))
        return f
    env = {"__builtins__": {"len": len, "print": lambda *a: None}, "pick": act("pick"), "place": act("place"),
           "top_block": lambda x: next((b for b, o in t.on.items() if o == x), None), "location": lambda b: t.on.get(b), "BLOCKS": list(t.b), "BOWLS": list(BOWL)}
    exec(compile(tree, "plan", "exec"), env)                                                             # noqa: S102


def episode(m, llm, t, goal, s, steps=14):
    log = []
    if m == "llm_task_planning":
        r = llm.ask(RULES + "\n" + PLAN, f"Scene: {t.text()} Task: {s}\nGive the complete numbered plan, one skill per line, end with done().")
        log.append(r)
        for ln in r.splitlines()[:30]:
            a = parse(ln, t) if re.search(r"[a-z]", ln, re.I) else None
            if a:
                if a[0] == "done":
                    break
                t.do(a)
    elif m == "code_as_policies":
        api = ("Write Python code only. Functions: pick(name), place(name), top_block(name) -> block lying on it or None, location(name). Names are "
               "strings such as 'red block', 'blue bowl', 'table'. Lists: BLOCKS, BOWLS. No imports.\nExample task: Put the red block in the blue bowl.\n"
               "```python\nb = top_block('red block')\nif b is not None:\n    pick(b)\n    place('table')\npick('red block')\nplace('blue bowl')\n```")
        r = llm.ask(RULES + "\n" + api, f"Scene: {t.text()} Task: {s}", 400)
        log.append(r)
        try:
            run_code(r, t)
        except Exception as e:
            log.append(f"{type(e).__name__}: {e}")
    elif m == "saycan":
        hist = []
        for k in range(steps):
            op = [("done", None)] + [a for a in t.skills() if t.can(a)]
            sc = llm.score(RULES + "\n" + PLAN, f"Scene: {t.text()} Task: {s}\nGive the complete numbered plan.",
                           "\n".join(f"{i + 1}. {show(a)}" for i, a in enumerate(hist)) + ("\n" if hist else "") + f"{k + 1}. ", [show(a) for a in op])
            a = op[int(sc.argmax())]
            log.append(show(a))
            if a[0] == "done":
                break
            t.do(a)
            hist.append(a)
    elif m == "inner_monologue":
        h = ""
        for k in range(steps):
            r = llm.ask(RULES + "\nSkills can fail; repeat a failed skill. Answer with exactly one skill, or done() when the task is finished.\n" + PLAN,
                        f"Task: {s}\n{h}Scene: {t.text()}\nNext skill:", 24)
            a = parse(r, t)
            log.append(r)
            if a is None or a[0] == "done":
                break
            ok = t.do(a)
            h += f"Robot: {show(a)}\nSuccess: {ok}\n"
    else:
        h = ""
        for k in range(2 * steps):
            r = k % 2
            sk = [show(a) for a in t.skills() if t.can(a, r)]
            o = [x for x in t.b + BOWL if t.reach(r, x)]
            q = llm.ask(RULES + " Two robots work together. Each one reaches only its own side and the middle zone. place(middle) hands a block over; "
                        "the other robot picks it there. Answer with exactly one skill, or wait() if the other robot has to act.",
                        f"You are robot {r + 1}. You reach: {', '.join(o)}, table, middle. Task for both: {s}\n{h[-1500:]}Scene: {t.text()}\n"
                        f"Skills possible now: {', '.join(sk)}, wait().\nYour skill:", 24)
            log.append(f"robot {r + 1}: {q}")
            a = None if "wait" in q.lower() else parse(q, t)
            if a and a[0] != "done":
                h += f"Robot {r + 1}: {show(a)} -> {'ok' if t.do(a, r) else 'not possible'}\n"
            else:
                h += f"Robot {r + 1}: wait\n"
            if solved(t, goal):
                break
    return solved(t, goal), log


def random_policy(robots, fail, steps, reps=20):
    hit = []
    for q in range(reps):
        g = np.random.default_rng(q)
        for t, goal, _ in tasks(robots=robots, fail=fail):
            for k in range(steps * robots):
                r = k % robots
                op = [a for a in t.skills() if t.can(a, r)]
                if op:
                    t.do(op[int(g.integers(len(op)))], r)
                if solved(t, goal):
                    break
            hit.append(solved(t, goal))
    return float(np.mean(hit))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    run, m = make_run(f"agt4_{a.model}", "P4_AGENT", "S-infer", 120), a.model

    def go():
        seed()
        robots, fail = 2 if m == "multi_robot" else 1, 0.2 if m == "inner_monologue" else 0.0
        ref, llm = random_policy(robots, fail, 14), LLM()
        ok, logs = [], []
        for i, (t, goal, s) in enumerate(tasks(a.n, robots, fail)):
            r, lg = episode(m, llm, t, goal, s)
            ok.append(r)
            logs.append(lg)
            run.log(i, success=float(r))
            with open(run.dir / "replies.jsonl", "a" if i else "w") as f:
                f.write(json.dumps(dict(task=s, success=r, replies=lg)) + "\n")
        same = all(episode(m, llm, t, goal, s)[1] == lg for (t, goal, s), lg in zip(tasks(5, robots, fail), logs))
        clean_hf(MID)
        by = [round(float(np.mean(ok[k::4])), 2) for k in range(4)]
        val = float(np.mean(ok))
        good = same and val > ref + 0.2
        return finish(run, "pass" if good else "fail", "above random feasible skills + 0.2, repeated replies equal" if good else
                      ("repeated replies differ" if not same else "not above random feasible skills + 0.2"), "task success rate", round(val, 4), round(ref, 4),
                      f"{NOTES[m]}; {MID}; {a.n} tasks, success for put / stack / tower / sort {by}; at most 14 steps per robot{gpu_note()}")
    guarded(run, NOTES[m], go)


if __name__ == "__main__":
    main()
