"""Scan Python for caching mistakes that run fine and bite later.

The cache was supposed to be an optimization. Then somebody put
``@lru_cache`` on a method, and every instance the process ever
created stayed alive forever, because the cache key holds ``self``
and the cache lives on the class. Somebody else cached a function
that returns a list, and one caller sorted the list in place, so
every later caller got the sorted version. An ``async def`` got a
``@cache``, which happily caches coroutine objects: the second
call returns the same coroutine, already awaited, and raises
``RuntimeError: cannot reuse already awaited coroutine``. A
hand-rolled ``_cache = {}`` grew for three weeks until the worker
was OOM-killed, because nothing in the file ever evicted an entry.
A cached helper read ``current_user`` from a global instead of
taking it as an argument, so the first user's dashboard was served
to everyone after them. None of these show up in a quick test.
They show up under load, after a restart, or in somebody else's
session.

cache-traps parses Python source with the standard library ``ast``
module and flags the shapes that produce those bugs, explaining in
plain English what the cache actually does with the code and what
to use instead: a bounded cache or a ``WeakKeyDictionary`` for
per-instance data, a copy (or a tuple / ``frozenset``) for mutable
results, ``async-lru`` or an explicit dict of tasks for async code,
a TTL or an eviction policy for anything that can go stale, and
the user/tenant/request identity in the key for anything
user-specific. It never imports or executes the code it scans.
Standard library only, Python 3.9+.

Detection is name- and shape-based. It knows that a decorator
called ``lru_cache`` is a cache, that a dict called ``_user_cache``
is a cache, and that ``request`` / ``current_user`` / ``session``
inside a cached function is request context leaking into a shared
entry. It does not know your types, and a cache hiding behind a
name like ``store`` is mostly invisible. That trade is deliberate
and documented in the README: the alternative, flagging every dict
and every decorator, would make the tool useless.
"""

import argparse
import ast
import json
import os
import re
import sys
from typing import Dict, List, NamedTuple, Optional, Set

__version__ = "0.1.0"

SEVERITY_RANK = {"error": 0, "warning": 1, "info": 2}

# Stable rule codes. The slug is the human-readable name; the code
# never changes once shipped, so CI baselines can key on it.
RULES = {
    "CT001": "syntax-error",
    "CT002": "cache-on-method",
    "CT003": "unbounded-cache",
    "CT004": "cached-mutable-return",
    "CT005": "cached-unhashable-annotation",
    "CT006": "cached-mutable-default",
    "CT007": "cache-on-async-function",
    "CT008": "cached-generator",
    "CT009": "cached-side-effects",
    "CT010": "cached-reads-request-context",
    "CT011": "cached-external-fetch-no-ttl",
    "CT012": "invalid-cache-arguments",
    "CT013": "typed-false-key-collapse",
    "CT014": "cache-on-class",
    "CT015": "cache-property-stacking",
    "CT016": "cached-property-mutable",
    "CT017": "cached-property-slots",
    "CT018": "cached-property-stale-after-mutation",
    "CT019": "ttl-nonpositive",
    "CT020": "cache-constructor-missing-maxsize",
    "CT021": "manual-cache-no-eviction",
    "CT022": "cache-stampede-no-lock",
    "CT023": "async-cache-stampede",
    "CT024": "constant-key-user-data",
    "CT025": "manual-cache-caches-failure",
    "CT026": "hash-cache-key",
    "CT027": "id-cache-key",
    "CT028": "str-dict-cache-key",
    "CT029": "joined-string-cache-key",
    "CT030": "volatile-cache-key",
    "CT031": "cache-key-ignores-arguments",
    "CT032": "pickle-cache-load",
    "CT033": "disk-cache-no-expiry",
    "CT034": "mutable-default-cache-dict",
    "CT035": "cached-function-mutates-argument",
    "CT036": "recursive-cache-tiny-maxsize",
    "CT037": "method-cache-clear-clears-all",
}


class Finding(NamedTuple):
    file: str
    line: int
    col: int
    severity: str  # "error", "warning" or "info"
    code: str       # stable code, e.g. "CT002"
    rule: str       # slug, e.g. "cache-on-method"
    message: str

    def __str__(self):
        return "%s:%d:%d: %s %s %s: %s" % (
            self.file, self.line, self.col, self.severity,
            self.code, self.rule, self.message)

    def as_dict(self):
        return {"file": self.file, "line": self.line,
                "col": self.col, "severity": self.severity,
                "code": self.code, "rule": self.rule,
                "message": self.message}


# ------------------------------------------------------------------
# Name classification. Detection is name- and shape-based only:
# the tool has no types and follows no imports into other files,
# so it leans on the names caching code conventionally uses.
# ------------------------------------------------------------------

# Decorators that memoize a plain function. alru_cache and friends
# are built for coroutines, so they are cached-but-async-safe.
CACHE_DECORATORS = {"lru_cache", "cache", "ttl_cache", "memoize",
                    "cached", "cachedmethod"}
ASYNC_SAFE_DECORATORS = {"alru_cache", "async_cache",
                         "async_lru_cache"}
ALL_CACHE_DECORATORS = CACHE_DECORATORS | ASYNC_SAFE_DECORATORS
# cachetools classes that need an explicit bound.
BOUNDED_CACHE_CLASSES = {"TTLCache", "LRUCache", "LFUCache",
                         "RRCache", "FIFOCache", "TLRUCache"}
# Annotations that can never be a cache key.
UNHASHABLE_ANNOTATIONS = {"list", "dict", "set", "bytearray"}
MUTABLE_CONSTRUCTORS = {"list", "dict", "set", "bytearray"}
# Names that say "this belongs to one user / one request".
USER_WORDS = {"user", "session", "request", "account", "tenant",
              "profile", "customer", "member", "current"}
REQUEST_CONTEXT_NAMES = {"request", "current_user", "session",
                         "g", "current_app"}
# Calls whose effect only happening on the first (uncached) call
# is a bug waiting for a cache hit.
SIDE_EFFECT_METHODS = {"write", "writelines", "commit", "save",
                       "delete", "send", "sendall", "post", "put",
                       "patch", "remove", "unlink", "rmdir",
                       "publish", "emit"}
FETCH_METHODS = {"get", "fetch", "execute", "query"}
MUTATING_METHODS = {"append", "extend", "insert", "pop", "clear",
                    "update", "add", "remove", "discard",
                    "popitem", "sort", "reverse", "setdefault"}
SKIP_DIRS = {".git", "__pycache__", "venv", ".venv", ".tox",
             "node_modules", ".mypy_cache", ".pytest_cache",
             ".eggs", "dist", "build"}


def _tokens(name):
    parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name or "")
    out = []
    for tok in re.split(r"[^A-Za-z]+", parts):
        tok = tok.lower()
        if not tok:
            continue
        if tok.endswith("ies") and len(tok) > 3:
            tok = tok[:-3] + "y"
        elif tok.endswith("s") and len(tok) > 3:
            tok = tok[:-1]
        out.append(tok)
    return out


def _num_literal(node):
    """Numeric literal value, folding a leading +/- sign."""
    if isinstance(node, ast.Constant) and \
            isinstance(node.value, (int, float)) and \
            not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and \
            isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _num_literal(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) \
                else value
    return None


def _is_none(node):
    return isinstance(node, ast.Constant) and node.value is None


def _call_name(node):
    """Dotted name of a call's function, e.g. 'functools.cache'."""
    parts = []
    cur = node.func if isinstance(node, ast.Call) else node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _short_name(node):
    name = _call_name(node)
    if name:
        return name.rsplit(".", 1)[-1]
    func = node.func if isinstance(node, ast.Call) else node
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def _dotted(node):
    """Dotted path of a Name/Attribute chain, else None."""
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _is_cache_name(name):
    return "cache" in _tokens(name) or \
        (name or "").lower().endswith("cache")


def _decorator_info(node):
    """(short_name, call_or_None) for a decorator expression."""
    if isinstance(node, ast.Call):
        return _short_name(node), node
    return _short_name(node), None


def _kwargs(call):
    out = {}
    if call is not None:
        for kw in call.keywords:
            if kw.arg is not None:
                out[kw.arg] = kw.value
    return out


def _params(func):
    args = func.args
    out = list(getattr(args, "posonlyargs", [])) + list(args.args)
    if args.vararg is not None:
        out.append(args.vararg)
    out.extend(args.kwonlyargs)
    if args.kwarg is not None:
        out.append(args.kwarg)
    return out


def _defaults(func):
    """Map parameter name -> default node."""
    args = func.args
    positional = list(getattr(args, "posonlyargs", [])) + \
        list(args.args)
    out = {}
    if args.defaults:
        for arg, default in zip(
                positional[len(positional) - len(args.defaults):],
                args.defaults):
            out[arg.arg] = default
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if default is not None:
            out[arg.arg] = default
    return out


def _is_mutable_literal(node):
    if isinstance(node, (ast.List, ast.Dict, ast.Set,
                         ast.ListComp, ast.DictComp, ast.SetComp)):
        return True
    if isinstance(node, ast.Call) and \
            _short_name(node) in MUTABLE_CONSTRUCTORS:
        return True
    return False


def _mutable_kind(node):
    if isinstance(node, (ast.List, ast.ListComp)):
        return "list"
    if isinstance(node, (ast.Dict, ast.DictComp)):
        return "dict"
    if isinstance(node, (ast.Set, ast.SetComp)):
        return "set"
    if isinstance(node, ast.Call):
        return _short_name(node)
    return "mutable value"


class _Scanner:
    def __init__(self, text, filename):
        self.text = text
        self.filename = filename
        self.findings = []
        self.parents = {}
        self.threaded = False
        self.has_disk_expire = False
        self.evicted_bases = set()   # dotted cache names evicted
        self.bounded_bases = set()   # TTLCache/LRUCache instances
        self.first_write_by_base = {}  # dotted name -> first node

    def add(self, node, severity, code, message):
        line = getattr(node, "lineno", 1) or 1
        col = (getattr(node, "col_offset", 0) or 0) + 1
        self.findings.append(Finding(
            self.filename, line, col, severity, code,
            RULES[code], message))

    # ----------------------------------------------------------
    def run(self):
        try:
            tree = ast.parse(self.text, filename=self.filename)
        except SyntaxError as exc:
            line = exc.lineno or 1
            col = exc.offset or 1
            self.findings.append(Finding(
                self.filename, line, col, "error", "CT001",
                RULES["CT001"],
                "this file does not parse (%s), so nothing in "
                "it was scanned; fix the syntax error and run "
                "cache-traps again" % (exc.msg or "syntax error")))
            return self.findings
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parents[child] = node
        self._precollect(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
                self._check_function(node)
            elif isinstance(node, ast.ClassDef):
                self._check_class(node)
            elif isinstance(node, ast.Call):
                self._check_call(node)
            elif isinstance(node, ast.Assign):
                self._check_assign(node)
            elif isinstance(node, ast.ExceptHandler):
                self._check_except(node)
        self._check_manual_caches()
        self._check_key_expressions(tree)
        self.findings.sort(key=lambda f: (f.line, f.col, f.code))
        return self.findings

    def _precollect(self, tree):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in ("threading", "concurrent"):
                        self.threaded = True
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[0] in (
                        "threading", "concurrent"):
                    self.threaded = True
            elif isinstance(node, ast.Name):
                if node.id in ("ThreadPoolExecutor", "Thread",
                               "threading"):
                    self.threaded = True
            elif isinstance(node, ast.Call):
                short = _short_name(node)
                kwargs = _kwargs(node)
                if "expire" in kwargs or "expire_after" in kwargs:
                    self.has_disk_expire = True
                # Eviction evidence for a manual cache dict.
                if isinstance(node.func, ast.Attribute) and \
                        node.func.attr in ("pop", "clear",
                                           "popitem", "expire"):
                    base = _dotted(node.func.value)
                    if base:
                        self.evicted_bases.add(base)
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    if isinstance(target, ast.Subscript):
                        base = _dotted(target.value)
                        if base:
                            self.evicted_bases.add(base)
            elif isinstance(node, ast.Assign) and \
                    isinstance(node.value, ast.Call) and \
                    _short_name(node.value) in \
                    BOUNDED_CACHE_CLASSES | {"Cache",
                                             "WeakKeyDictionary",
                                             "WeakValueDictionary"}:
                for target in node.targets:
                    dotted = _dotted(target)
                    if dotted:
                        self.bounded_bases.add(dotted)
            elif isinstance(node, ast.Compare):
                # `if len(cache) > 1000:` style bound checks.
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and \
                            _short_name(sub) == "len" and sub.args:
                        base = _dotted(sub.args[0])
                        if base and _is_cache_name(
                                base.rsplit(".", 1)[-1]):
                            self.evicted_bases.add(base)

    def _enclosing(self, node, kinds):
        cur = self.parents.get(node)
        while cur is not None:
            if isinstance(cur, kinds):
                return cur
            cur = self.parents.get(cur)
        return None

    def _own_nodes(self, func):
        """Nodes in func's body, not descending into nested
        functions or classes (those get checked on their own)."""
        stack = list(func.body)
        while stack:
            node = stack.pop()
            yield node
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef,
                                      ast.AsyncFunctionDef,
                                      ast.ClassDef)):
                    continue
                stack.append(child)

    # ----------------------------------------------------------
    # Decorated functions
    # ----------------------------------------------------------
    def _check_function(self, func):
        decorators = [_decorator_info(d)
                      for d in func.decorator_list]
        names = [name for name, _ in decorators]
        cache_decs = [(name, call, dec) for (name, call), dec
                      in zip(decorators, func.decorator_list)
                      if name in ALL_CACHE_DECORATORS]
        is_cached = bool(cache_decs)
        is_cached_property = "cached_property" in names
        params = _params(func)
        param_names = [p.arg for p in params]
        defaults = _defaults(func)
        parent = self.parents.get(func)
        in_class = isinstance(parent, ast.ClassDef)

        for name, call, dec in cache_decs:
            self._check_cache_decorator(name, call, dec, func)

        if "property" in names and is_cached:
            self.add(
                func, "error", "CT015",
                "@property stacked with a cache decorator on "
                "'%s': in one order the property object itself "
                "gets cached and every access returns the same "
                "property object instead of a value, in the "
                "other the cache wrapper is not a descriptor "
                "and 'self' handling breaks. Use "
                "functools.cached_property for a per-instance "
                "computed attribute, or cache a plain method "
                "and call it" % func.name)
        if is_cached_property and is_cached:
            self.add(
                func, "error", "CT015",
                "@cached_property stacked with a cache decorator "
                "on '%s': cached_property already memoizes per "
                "instance in __dict__; wrapping it in lru_cache "
                "caches the descriptor (or the wrapper) instead "
                "of the value and pins instances. Pick one: "
                "cached_property alone is almost always what "
                "was meant" % func.name)

        # CT034: a cache dict as a default argument is one dict
        # shared by every call that omits it.
        for param in params:
            default = defaults.get(param.arg)
            if default is not None and _is_cache_name(param.arg) \
                    and isinstance(default, (ast.Dict, ast.List,
                                             ast.Set)):
                self.add(
                    default, "warning", "CT034",
                    "default argument '%s={...}' is evaluated "
                    "once, so every call that omits it shares the "
                    "same cache dict: entries leak between "
                    "callers, tests and requests, and the dict "
                    "only ever grows. Use '%s=None' and create "
                    "the dict inside, or make the cache an "
                    "explicit object with a bound and a TTL"
                    % (param.arg, param.arg))

        if is_cached_property:
            for node in self._own_nodes(func):
                if isinstance(node, ast.Return) and \
                        node.value is not None and \
                        _is_mutable_literal(node.value):
                    self.add(
                        node, "warning", "CT016",
                        "cached_property '%s' returns a %s: the "
                        "same object is stored in the instance "
                        "__dict__ and handed out on every access, "
                        "so one caller mutating it (append, "
                        "pop, item assignment) changes what "
                        "every later access sees, with no "
                        "recomputation. Return a tuple / "
                        "frozenset, or return a copy"
                        % (func.name, _mutable_kind(node.value)))
                    break

        if not is_cached:
            self._check_manual_patterns(func)
            return

        # CT002: cache on a method pins self (or cls).
        if in_class and param_names and \
                param_names[0] in ("self", "cls") and \
                "staticmethod" not in names:
            who = param_names[0]
            self.add(
                func, "warning", "CT002",
                "cache decorator on method '%s': the cache lives "
                "on the class and the key includes '%s', so "
                "every instance ever passed in is kept alive "
                "by the cache until eviction -- with @cache or "
                "maxsize=None that is forever, and even bounded "
                "it turns instance lifetime into cache "
                "pressure. Cache a module-level function of the "
                "plain arguments, use functools.cached_property "
                "for per-instance values, or key a "
                "WeakKeyDictionary by the instance"
                % (func.name, who))

        # CT007: caching coroutines.
        if isinstance(func, ast.AsyncFunctionDef) and any(
                name in CACHE_DECORATORS
                for name, _, _ in cache_decs):
            self.add(
                func, "error", "CT007",
                "cache decorator on async function '%s': the "
                "cache stores the coroutine object, not the "
                "awaited result, so the second call with the "
                "same arguments returns the same coroutine -- "
                "already awaited -- and raises RuntimeError: "
                "cannot reuse already awaited coroutine. Use "
                "an async-aware cache (async-lru's alru_cache) "
                "or cache the awaited value in an explicit "
                "dict" % func.name)

        # CT005 / CT006: arguments that can never be keys.
        for param in params:
            annotation = param.annotation
            if annotation is not None:
                for sub in ast.walk(annotation):
                    short = _short_name(sub) \
                        if isinstance(sub, (ast.Name,
                                            ast.Attribute,
                                            ast.Subscript)) \
                        else None
                    if isinstance(sub, ast.Subscript):
                        short = _short_name(sub.value)
                    if short in UNHASHABLE_ANNOTATIONS:
                        self.add(
                            param, "error", "CT005",
                            "cached function '%s' takes '%s' "
                            "annotated as %s: cache keys must be "
                            "hashable and a %s is not, so calling "
                            "it raises TypeError: unhashable "
                            "type. Accept a tuple / frozenset, "
                            "or convert to a hashable key "
                            "(tuple(sorted(...))) before the "
                            "cached call"
                            % (func.name, param.arg, short, short))
                        break
            default = defaults.get(param.arg)
            if default is not None and isinstance(
                    default, (ast.List, ast.Dict, ast.Set)):
                self.add(
                    default, "error", "CT006",
                    "cached function '%s' has mutable default "
                    "'%s=%s': calling it without that argument "
                    "passes the default object as part of the "
                    "cache key, and an unhashable default "
                    "raises TypeError before the body runs -- "
                    "and even where it does not, the shared "
                    "default is mutated across calls. Use a "
                    "None sentinel or a tuple/frozenset "
                    "default" % (func.name, param.arg,
                                 _mutable_kind(default)))

        body = list(self._own_nodes(func))

        # CT004: mutable return shared by every caller.
        for node in body:
            if isinstance(node, ast.Return) and \
                    node.value is not None and \
                    _is_mutable_literal(node.value):
                self.add(
                    node, "warning", "CT004",
                    "cached function '%s' returns a %s: every "
                    "caller gets the same object out of the "
                    "cache, so one caller mutating it (sort, "
                    "append, pop, item assignment) silently "
                    "changes the cached value for everyone "
                    "after them. Return a tuple / frozenset, "
                    "or return a copy of the cached value"
                    % (func.name, _mutable_kind(node.value)))
                break

        # CT008: cached generator, exhausted after first use.
        for node in body:
            is_yield = isinstance(node, (ast.Yield, ast.YieldFrom))
            is_genexp = isinstance(node, ast.Return) and \
                isinstance(node.value, ast.GeneratorExp)
            if is_yield or is_genexp:
                self.add(
                    node, "warning", "CT008",
                    "cached function '%s' %s: the cache stores "
                    "one generator object, the first caller "
                    "exhausts it, and every later caller with "
                    "the same arguments iterates an empty, "
                    "already-consumed generator. Materialize "
                    "to a tuple inside the cached function and "
                    "iterate that" % (
                        func.name,
                        "yields" if is_yield
                        else "returns a generator expression"))
                break

        self._check_cached_body(func, body, param_names, cache_decs)
        self._check_recursive(func, cache_decs, body)
        self._check_manual_patterns(func)

    def _check_cache_decorator(self, name, call, dec, func):
        kwargs = _kwargs(call)
        # CT012: arguments the decorator will reject, or that
        # silently disable caching.
        if name == "cache" and call is not None and \
                (call.args or call.keywords):
            self.add(
                dec, "error", "CT012",
                "functools.cache() takes no arguments -- it is "
                "exactly lru_cache(maxsize=None) -- so "
                "@cache(...) raises TypeError at import time. "
                "Use @lru_cache(maxsize=...) for a bounded "
                "cache or bare @cache for an unbounded one")
        if name == "lru_cache" and call is not None:
            unknown = [k for k in kwargs
                       if k not in ("maxsize", "typed")]
            for key in unknown:
                self.add(
                    dec, "error", "CT012",
                    "lru_cache() got an unexpected keyword "
                    "argument '%s' and raises TypeError at "
                    "import time; it accepts only maxsize and "
                    "typed. A TTL needs cachetools' ttl_cache "
                    "or an explicit expiry check" % key)
            if len(call.args) > 2:
                self.add(
                    dec, "error", "CT012",
                    "lru_cache() takes at most two positional "
                    "arguments (maxsize, typed); this raises "
                    "TypeError at import time")
            maxsize_node = kwargs.get("maxsize")
            if maxsize_node is None and call.args:
                maxsize_node = call.args[0]
            if maxsize_node is not None:
                self._check_maxsize(maxsize_node, dec, func)
            typed_node = kwargs.get("typed")
            if typed_node is None and len(call.args) > 1:
                typed_node = call.args[1]
            if typed_node is not None:
                if isinstance(typed_node, ast.Constant) and \
                        typed_node.value is False:
                    # CT013
                    self.add(
                        dec, "info", "CT013",
                        "lru_cache(typed=False) on '%s': 1, "
                        "True and 1.0 hash and compare equal, "
                        "so they share one cache entry and the "
                        "result computed for one is returned "
                        "for the others -- the same for '1' "
                        "vs b'1' style near-misses in other "
                        "types. typed=True keys on the type "
                        "too, at a small cost" % func.name)
                elif isinstance(typed_node, ast.Constant) and \
                        not isinstance(typed_node.value, bool):
                    self.add(
                        dec, "error", "CT012",
                        "lru_cache(typed=...) expects a bool; "
                        "a non-bool literal here is almost "
                        "certainly a positional mix-up")
        # CT003: unbounded growth.
        if name == "cache" and call is None:
            self.add(
                dec, "info", "CT003",
                "@cache on '%s' is lru_cache(maxsize=None): "
                "entries are never evicted, so if the argument "
                "space is not small and closed (ids, queries, "
                "user input) the cache grows for the life of "
                "the process. @lru_cache(maxsize=...) bounds "
                "it; keep @cache only where the key space is "
                "provably finite" % func.name)
        elif name == "lru_cache" and call is not None:
            maxsize_node = kwargs.get("maxsize")
            if maxsize_node is None and call.args:
                maxsize_node = call.args[0]
            if maxsize_node is not None and _is_none(maxsize_node):
                self.add(
                    dec, "warning", "CT003",
                    "lru_cache(maxsize=None) on '%s' never "
                    "evicts: every distinct argument tuple is "
                    "kept for the life of the process, which "
                    "is a slow memory leak whenever arguments "
                    "come from ids, queries or user input. "
                    "Give it a maxsize, or use a TTL cache if "
                    "entries also go stale" % func.name)

    def _check_maxsize(self, node, dec, func):
        if _is_none(node):
            return
        if isinstance(node, ast.Constant) and \
                isinstance(node.value, bool):
            self.add(
                dec, "warning", "CT012",
                "lru_cache(maxsize=%s) on '%s': a bool is an "
                "int in Python, so this silently means "
                "maxsize=%d. Write the number you mean"
                % (node.value, func.name, int(node.value)))
            return
        value = _num_literal(node)
        if value is None:
            if isinstance(node, ast.Constant) and \
                    isinstance(node.value, str):
                self.add(
                    dec, "error", "CT012",
                    "lru_cache(maxsize=%r) on '%s' raises "
                    "TypeError: maxsize must be an int or "
                    "None" % (node.value, func.name))
            return
        if isinstance(value, float):
            self.add(
                dec, "error", "CT012",
                "lru_cache(maxsize=%s) on '%s' raises "
                "TypeError: maxsize must be an int or None, "
                "not a float" % (value, func.name))
        elif value <= 0:
            self.add(
                dec, "warning", "CT012",
                "lru_cache(maxsize=%s) on '%s' disables "
                "caching entirely (the wrapper still runs, "
                "currsize stays 0): every call recomputes, "
                "which is usually a sign the bound was meant "
                "to be None (unbounded) or a positive number"
                % (value, func.name))

    def _check_cached_body(self, func, body, param_names,
                           cache_decs=()):
        # CT010: request/user context read from a global is not
        # part of the key, so the first caller's entry is served
        # to everyone.
        assigned = set()
        for node in body:
            if isinstance(node, ast.Name) and \
                    isinstance(node.ctx, ast.Store):
                assigned.add(node.id)
        for node in body:
            if isinstance(node, ast.Name) and \
                    isinstance(node.ctx, ast.Load) and \
                    node.id in REQUEST_CONTEXT_NAMES and \
                    node.id not in param_names and \
                    node.id not in assigned:
                self.add(
                    node, "error", "CT010",
                    "cached function '%s' reads '%s' from the "
                    "surrounding context instead of taking it "
                    "as an argument: it is not part of the "
                    "cache key, so the value computed for the "
                    "first user/request is served to every "
                    "later caller with the same arguments -- "
                    "a cross-user data leak, not just a stale "
                    "read. Pass the user/tenant id in as an "
                    "argument so it lands in the key"
                    % (func.name, node.id))
                break

        # CT009 / CT011: side effects and external fetches.
        for node in body:
            if not isinstance(node, ast.Call):
                continue
            short = _short_name(node)
            dotted = _call_name(node) or ""
            root = dotted.split(".")[0]
            if short == "print" or root in ("logging", "logger",
                                            "log"):
                self.add(
                    node, "warning", "CT009",
                    "cached function '%s' calls %s(): the side "
                    "effect happens only on a cache miss, so "
                    "logs, prints and notifications silently "
                    "stop for repeated arguments and resume "
                    "when an entry is evicted. Move the side "
                    "effect outside the cached function, or "
                    "cache only the pure computation"
                    % (func.name, dotted or short))
                break
            if short in SIDE_EFFECT_METHODS and \
                    isinstance(node.func, ast.Attribute):
                self.add(
                    node, "warning", "CT009",
                    "cached function '%s' calls .%s(): the "
                    "side effect happens only on a cache "
                    "miss, so repeated calls with the same "
                    "arguments skip the write/send/commit "
                    "entirely and the outside world quietly "
                    "diverges from what callers asked for. "
                    "Keep cached functions pure; do the "
                    "effect outside the cache"
                    % (func.name, short))
                break
        has_ttl = any(
            name == "ttl_cache" or "ttl" in _kwargs(call)
            for name, call, _dec in cache_decs)
        for node in body:
            if has_ttl:
                break
            if not isinstance(node, ast.Call):
                continue
            dotted = _call_name(node) or ""
            root = dotted.split(".")[0]
            short = _short_name(node)
            is_fetch = (root in ("requests", "httpx", "urllib")
                        and short in ("get", "request",
                                      "urlopen")) or \
                short == "urlopen" or \
                (short == "execute" and
                 isinstance(node.func, ast.Attribute))
            if is_fetch:
                self.add(
                    node, "warning", "CT011",
                    "cached function '%s' fetches from outside "
                    "the process (%s) with no TTL: lru_cache "
                    "entries never expire, they only get "
                    "evicted under pressure, so a price, "
                    "permission or config value can be served "
                    "stale for the life of the process. Use "
                    "a TTL cache (cachetools.TTLCache / "
                    "ttl_cache) or store a timestamp and "
                    "check it" % (func.name, dotted or short))
                break

        # CT035: mutating an argument the key was built from.
        params = set(param_names) - {"self", "cls"}
        for node in body:
            target = None
            if isinstance(node, ast.Call) and \
                    isinstance(node.func, ast.Attribute) and \
                    node.func.attr in MUTATING_METHODS and \
                    isinstance(node.func.value, ast.Name) and \
                    node.func.value.id in params:
                target = node.func.value.id
            elif isinstance(node, (ast.Assign, ast.AugAssign,
                                   ast.Delete)):
                targets = node.targets if isinstance(
                    node, (ast.Assign, ast.Delete)) else [node.target]
                for tgt in targets:
                    if isinstance(tgt, ast.Subscript) and \
                            isinstance(tgt.value, ast.Name) and \
                            tgt.value.id in params:
                        target = tgt.value.id
            if target:
                self.add(
                    node, "warning", "CT035",
                    "cached function '%s' mutates its argument "
                    "'%s': the cache key was built from the "
                    "argument as passed, the caller's object "
                    "changes under them, and a later call with "
                    "the mutated object can hit (or miss) an "
                    "entry computed for different contents. "
                    "Copy before mutating, or take immutable "
                    "arguments" % (func.name, target))
                break

    def _check_recursive(self, func, cache_decs, body):
        recursive = any(
            isinstance(node, ast.Call) and
            _short_name(node) == func.name for node in body)
        if not recursive:
            return
        for name, call, dec in cache_decs:
            if name != "lru_cache" or call is None:
                continue
            kwargs = _kwargs(call)
            maxsize_node = kwargs.get("maxsize")
            if maxsize_node is None and call.args:
                maxsize_node = call.args[0]
            value = _num_literal(maxsize_node) \
                if maxsize_node is not None else None
            if value is not None and 0 < value < 8:
                self.add(
                    dec, "info", "CT036",
                    "recursive cached function '%s' has "
                    "maxsize=%s: recursion needs the working "
                    "set of subproblems resident, and a cache "
                    "this small evicts entries the recursion "
                    "is about to reuse, quietly returning to "
                    "exponential recomputation. Size the cache "
                    "to the subproblem count, or use "
                    "maxsize=None for a closed input space"
                    % (func.name, value))

    # ----------------------------------------------------------
    # Classes
    # ----------------------------------------------------------
    def _check_class(self, cls):
        for dec in cls.decorator_list:
            name, _call = _decorator_info(dec)
            if name in ALL_CACHE_DECORATORS:
                # CT014
                self.add(
                    dec, "warning", "CT014",
                    "cache decorator on class '%s': construction "
                    "is memoized, so every caller with the same "
                    "arguments gets the same instance -- shared "
                    "mutable state, mutations visible to "
                    "unrelated callers, and instances pinned "
                    "for the life of the cache. If interning is "
                    "really meant, make the class immutable "
                    "(frozen dataclass / __slots__ with no "
                    "setters) and say so; otherwise cache a "
                    "factory function returning copies"
                    % cls.name)
        methods = [n for n in cls.body
                   if isinstance(n, (ast.FunctionDef,
                                     ast.AsyncFunctionDef))]
        cached_props = {}
        slots = None
        for node in cls.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and
                    t.id == "__slots__" for t in node.targets):
                slots = node
        for method in methods:
            names = [_decorator_info(d)[0]
                     for d in method.decorator_list]
            if "cached_property" in names:
                cached_props[method.name] = method
        if cached_props and slots is not None:
            slot_names = set()
            if isinstance(slots.value, (ast.List, ast.Tuple,
                                        ast.Set)):
                for elt in slots.value.elts:
                    if isinstance(elt, ast.Constant):
                        slot_names.add(elt.value)
            elif isinstance(slots.value, ast.Constant):
                slot_names.add(slots.value.value)
            if "__dict__" not in slot_names:
                for prop_name, method in cached_props.items():
                    # CT017
                    self.add(
                        method, "error", "CT017",
                        "cached_property '%s' in class '%s' "
                        "which defines __slots__ without "
                        "'__dict__': cached_property stores "
                        "the value in the instance __dict__, "
                        "there is none, and the first access "
                        "raises TypeError. Add '__dict__' to "
                        "__slots__ (giving up some of the "
                        "saving), store the value in a "
                        "dedicated slot by hand, or drop "
                        "cached_property"
                        % (prop_name, cls.name))
        # CT018: mutating the underlying state without clearing
        # the cached_property.
        if cached_props:
            cleared = set()
            for method in methods:
                for node in ast.walk(method):
                    if isinstance(node, ast.Delete):
                        for target in node.targets:
                            dotted = _dotted(target)
                            if dotted:
                                cleared.add(
                                    dotted.rsplit(".", 1)[-1])
            for method in methods:
                if method.name in cached_props:
                    continue
                if method.name == "__init__":
                    continue
                mutated = []
                for node in self._own_nodes(method):
                    targets = []
                    if isinstance(node, ast.Assign):
                        targets = node.targets
                    elif isinstance(node, ast.AugAssign):
                        targets = [node.target]
                    for target in targets:
                        if isinstance(target, ast.Attribute) and \
                                isinstance(target.value, ast.Name) \
                                and target.value.id == "self":
                            mutated.append(target.attr)
                if mutated:
                    for prop_name in cached_props:
                        if prop_name not in cleared and \
                                prop_name not in mutated:
                            self.add(
                                method, "warning", "CT018",
                                "method '%s' mutates self.%s "
                                "but nothing deletes "
                                "self.%s: the cached_property "
                                "keeps serving the value "
                                "computed from the old state, "
                                "so the object disagrees with "
                                "itself until it is recreated. "
                                "Add 'del self.%s' where the "
                                "state changes, or do not cache "
                                "a value derived from mutable "
                                "state" % (method.name,
                                           mutated[0], prop_name,
                                           prop_name))
                            break

    # ----------------------------------------------------------
    # Manual dict caches, stampedes, key-ignores-arguments
    # ----------------------------------------------------------
    def _cache_base(self, node):
        """Dotted name if node is a subscript/attribute chain
        rooted at a cache-named dict, else None."""
        dotted = _dotted(node)
        if dotted and _is_cache_name(dotted.rsplit(".", 1)[-1]):
            return dotted
        return None

    def _check_manual_patterns(self, func):
        body = list(self._own_nodes(func))
        has_lock = any(
            isinstance(node, (ast.With, ast.AsyncWith)) and any(
                "lock" in _tokens(_dotted(item.context_expr)
                                   or "")
                for item in node.items)
            for node in body) or any(
            isinstance(node, ast.Call) and
            _short_name(node) in ("acquire",) and
            "lock" in _tokens(_call_name(node) or "")
            for node in body)
        params = [p.arg for p in _params(func)
                  if p.arg not in ("self", "cls")]
        for node in body:
            # Check-then-set: `if k not in cache: cache[k] = ...`
            # or `if k in cache: return ...` then set below.
            if isinstance(node, ast.If):
                test_text = ast.dump(node.test)
                checks_cache = any(
                    isinstance(sub, ast.Subscript) or
                    (isinstance(sub, ast.Name) and
                     _is_cache_name(sub.id)) or
                    (isinstance(sub, ast.Attribute) and
                     _is_cache_name(sub.attr))
                    for sub in ast.walk(node.test))
                sets_in_body = [sub for sub in ast.walk(node)
                                if isinstance(sub, ast.Assign)
                                and any(isinstance(t, ast.Subscript)
                                        and self._cache_base(t.value)
                                        for t in sub.targets)]
                if checks_cache and sets_in_body and \
                        "In" in test_text:
                    awaits = any(isinstance(sub, ast.Await)
                                 for sub in ast.walk(node))
                    if isinstance(func, ast.AsyncFunctionDef) \
                            and awaits and not has_lock:
                        # CT023
                        self.add(
                            node, "warning", "CT023",
                            "async check-then-set on a cache "
                            "in '%s' with an await between the "
                            "check and the store and no lock: "
                            "every concurrent caller misses, "
                            "all of them run the expensive "
                            "computation (the cache stampede), "
                            "and the last writer wins. Guard "
                            "with an asyncio.Lock, or store "
                            "the Task itself so concurrent "
                            "callers await one computation"
                            % func.name)
                    elif self.threaded and not has_lock:
                        # CT022
                        self.add(
                            node, "warning", "CT022",
                            "check-then-set on a cache in "
                            "'%s' in threaded code with no "
                            "lock: two threads can both miss, "
                            "both compute, and both store -- "
                            "the cache stampede -- and with a "
                            "non-atomic value construction "
                            "readers can observe a half-built "
                            "entry. Hold a lock around the "
                            "check-and-set, or use a "
                            "thread-safe cache with per-key "
                            "locking" % func.name)
            # CT031: key is one parameter, other parameters
            # affect the value but not the key.
            if isinstance(node, ast.Assign) and len(params) >= 2:
                for target in node.targets:
                    if isinstance(target, ast.Subscript) and \
                            self._cache_base(target.value) and \
                            isinstance(target.slice, ast.Name) \
                            and target.slice.id in params:
                        others = [p for p in params
                                  if p != target.slice.id]
                        used = {sub.id for sub in ast.walk(node)
                                if isinstance(sub, ast.Name)}
                        ignored = [p for p in others
                                   if p in used]
                        if ignored:
                            self.add(
                                node, "warning", "CT031",
                                "cache key in '%s' is only "
                                "'%s', but the stored value "
                                "also depends on %s: a later "
                                "call with the same '%s' and a "
                                "different %s gets the first "
                                "call's entry back. Key on "
                                "every argument that changes "
                                "the result -- a tuple of all "
                                "of them is the usual shape"
                                % (func.name, target.slice.id,
                                   ", ".join("'%s'" % p
                                             for p in ignored),
                                   target.slice.id,
                                   ", ".join("'%s'" % p
                                             for p in ignored)))

    def _check_assign(self, node):
        for target in node.targets:
            if not isinstance(target, ast.Subscript):
                continue
            base = self._cache_base(target.value)
            if not base:
                continue
            if base not in self.first_write_by_base:
                self.first_write_by_base[base] = node
            # CT024: user-specific data under a constant key.
            key = target.slice
            value_names = [sub.id for sub in ast.walk(node.value)
                           if isinstance(sub, ast.Name)]
            value_attrs = [sub.attr for sub in ast.walk(node.value)
                           if isinstance(sub, ast.Attribute)]
            userish = [n for n in value_names + value_attrs
                       if set(_tokens(n)) & USER_WORDS]
            key_const = isinstance(key, ast.Constant) and \
                isinstance(key.value, str)
            key_userish = key_const and \
                bool(set(_tokens(key.value)) & USER_WORDS)
            if key_const and (userish or key_userish):
                self.add(
                    node, "error", "CT024",
                    "user-specific value stored in cache '%s' "
                    "under the constant key %r: there is one "
                    "slot for everybody, so the next user or "
                    "request reads the previous one's data -- "
                    "a cross-user leak that looks like a "
                    "heisenbug in testing with one account. "
                    "Key by the user/session/tenant id, and "
                    "bound and expire the entries"
                    % (base, key.value))

    def _check_except(self, node):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and any(
                    isinstance(t, ast.Subscript) and
                    self._cache_base(t.value)
                    for t in sub.targets):
                # CT025
                self.add(
                    sub, "warning", "CT025",
                    "a fallback value is stored in the cache "
                    "from an except handler: the failure is "
                    "now cached, so a transient error (a "
                    "timeout, a 503, a briefly-down database) "
                    "is served as the answer until eviction "
                    "or expiry, long after the dependency "
                    "recovered. Cache successes; let failures "
                    "retry, or cache them with a very short "
                    "separate TTL")
                return

    def _check_manual_caches(self):
        for base, node in self.first_write_by_base.items():
            if base in self.evicted_bases or \
                    base in self.bounded_bases:
                continue
            # CT021
            self.add(
                node, "warning", "CT021",
                "manual cache '%s' is only ever written: "
                "nothing in this file evicts, expires or "
                "bounds it (no pop/clear/popitem, no del, no "
                "size check), so it grows by one entry per "
                "distinct key for the life of the process -- "
                "the classic slow OOM. Use "
                "functools.lru_cache, cachetools.TTLCache, "
                "or add an explicit bound and expiry" % base)

    # ----------------------------------------------------------
    # Call sites: TTLs, constructors, pickle, disk caches
    # ----------------------------------------------------------
    def _check_call(self, node):
        short = _short_name(node)
        dotted = _call_name(node) or ""
        kwargs = _kwargs(node)

        # CT037: self.method.cache_clear() clears every instance.
        if short == "cache_clear" and \
                isinstance(node.func, ast.Attribute) and \
                isinstance(node.func.value, ast.Attribute):
            self.add(
                node, "info", "CT037",
                "%s() clears the cache for every instance, "
                "not just this one: a cache decorator on a "
                "method creates one cache on the class, keyed "
                "by self, so there is no per-instance clear. "
                "If instances need independent invalidation, "
                "the cache belongs on the instance "
                "(cached_property, or an explicit dict)"
                % dotted)

        # CT019: non-positive TTL.
        if short in BOUNDED_CACHE_CLASSES | {"ttl_cache",
                                             "cached", "Cache"}:
            ttl_node = None
            for key in ("ttl", "expires", "expire"):
                if key in kwargs:
                    ttl_node = kwargs[key]
                    break
            if ttl_node is None and short == "TTLCache" and \
                    len(node.args) > 1:
                ttl_node = node.args[1]
            value = _num_literal(ttl_node) \
                if ttl_node is not None else None
            if value is not None and value <= 0:
                self.add(
                    node, "error", "CT019",
                    "%s(ttl=%s): entries expire immediately "
                    "(or the constructor rejects it), so the "
                    "cache never hits and every call pays the "
                    "full computation plus cache overhead -- "
                    "usually a units mix-up (milliseconds "
                    "passed as seconds, or a config value "
                    "that arrived as 0). Give it a positive "
                    "TTL in seconds" % (short, value))

        # CT020: bounded cache class without its bound.
        if short in BOUNDED_CACHE_CLASSES:
            has_maxsize = bool(node.args) or "maxsize" in kwargs
            if not has_maxsize:
                self.add(
                    node, "error", "CT020",
                    "%s() without maxsize raises TypeError: "
                    "cachetools cache classes require an "
                    "explicit bound -- that bound is the "
                    "whole point, since an unbounded dict "
                    "with a fancy name still grows forever. "
                    "Pass maxsize=... (and ttl=... for "
                    "TTLCache)" % short)

        # CT032: pickle-loading cache contents.
        if short in ("load", "loads") and \
                dotted.split(".")[0] in ("pickle", "marshal",
                                         "dill", "shelve"):
            context = ""
            if node.args:
                context = " ".join(
                    getattr(sub, "id", "") or
                    getattr(sub, "attr", "") or
                    (sub.value if isinstance(sub, ast.Constant)
                     and isinstance(sub.value, str) else "")
                    for sub in ast.walk(node.args[0]))
            func = self._enclosing(
                node, (ast.FunctionDef, ast.AsyncFunctionDef))
            func_name = func.name if func else ""
            parent = self.parents.get(node)
            target_name = ""
            if isinstance(parent, ast.Assign):
                target_name = " ".join(
                    _dotted(t) or "" for t in parent.targets)
            with_context = ""
            ancestor = self.parents.get(node)
            while ancestor is not None:
                if isinstance(ancestor, (ast.With, ast.AsyncWith)):
                    with_context = " ".join(
                        sub.value for item in ancestor.items
                        for sub in ast.walk(item.context_expr)
                        if isinstance(sub, ast.Constant)
                        and isinstance(sub.value, str))
                    break
                ancestor = self.parents.get(ancestor)
            if _is_cache_name(context) or "cache" in context or \
                    "cache" in with_context or \
                    _is_cache_name(func_name) or \
                    _is_cache_name(target_name):
                self.add(
                    node, "error", "CT032",
                    "%s() on cache data: unpickling is code "
                    "execution, so anyone who can write to "
                    "the cache (a shared Redis, a world-"
                    "writable cache directory, another "
                    "tenant) gets arbitrary code execution in "
                    "this process, and a stale pickle from an "
                    "older deploy can also resurrect objects "
                    "whose classes have moved. Serialize "
                    "cache values as JSON or another data-only "
                    "format, and sign anything that must be "
                    "pickled" % dotted)

        # CT033: disk / HTTP caches with no expiry anywhere.
        is_disk_cache = short == "Cache" and \
            dotted.split(".")[0] in ("diskcache",)
        is_shelve = dotted == "shelve.open"
        is_requests_cache = short in ("install_cache",
                                      "CachedSession") and \
            "expire_after" not in kwargs
        if is_disk_cache or is_shelve:
            parent = self.parents.get(node)
            target_cache_named = False
            if isinstance(parent, ast.Assign):
                target_cache_named = any(
                    _is_cache_name((_dotted(t) or "")
                                   .rsplit(".", 1)[-1])
                    for t in parent.targets)
            if (is_disk_cache or target_cache_named) and \
                    not self.has_disk_expire:
                self.add(
                    node, "info", "CT033",
                    "%s with no expiry set anywhere in this "
                    "file: on-disk cache entries outlive the "
                    "process and the deploy, so stale values "
                    "survive restarts and code changes that "
                    "were supposed to fix them, and the "
                    "directory grows without bound. Set an "
                    "expire/TTL per entry or a size limit, "
                    "and version the cache directory when "
                    "the value format changes" % dotted)
        elif is_requests_cache:
            self.add(
                node, "info", "CT033",
                "%s() without expire_after: cached HTTP "
                "responses are kept indefinitely by default "
                "in several requests-cache versions, so an "
                "API answer from last week is served as "
                "current. Pass expire_after=... (and "
                "allowable methods/statuses) deliberately"
                % dotted)

    # ----------------------------------------------------------
    # Cache-key expressions
    # ----------------------------------------------------------
    def _key_expressions(self, tree):
        """Yield (node, key_expr) for shapes that build a key."""
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and \
                    self._cache_base(node.value):
                yield node, node.slice
            elif isinstance(node, ast.Call) and \
                    isinstance(node.func, ast.Attribute) and \
                    node.func.attr in ("get", "setdefault",
                                       "pop", "__contains__") and \
                    self._cache_base(node.func.value) and \
                    node.args:
                yield node, node.args[0]
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    dotted = _dotted(target) or ""
                    last = dotted.rsplit(".", 1)[-1]
                    if "cache" in _tokens(last) and \
                            "key" in _tokens(last):
                        yield node, node.value

    def _check_key_expressions(self, tree):
        seen = set()
        for node, key in self._key_expressions(tree):
            for sub in ast.walk(key):
                if not isinstance(sub, ast.Call):
                    continue
                short = _short_name(sub)
                dotted = _call_name(sub) or ""
                marker = (node.lineno, node.col_offset)
                if short == "hash" and ("CT026", marker) \
                        not in seen:
                    seen.add(("CT026", marker))
                    # CT026
                    self.add(
                        sub, "warning", "CT026",
                        "hash() used to build a cache key: "
                        "string and bytes hashing is "
                        "randomized per process unless "
                        "PYTHONHASHSEED is pinned, so the "
                        "same key hashes differently after a "
                        "restart and in every other worker -- "
                        "a shared or on-disk cache then "
                        "misses (or collides) unpredictably. "
                        "Use the value itself as the key, or "
                        "a stable digest (hashlib.sha256) "
                        "where a fixed-size key is needed")
                elif short == "id" and ("CT027", marker) \
                        not in seen:
                    seen.add(("CT027", marker))
                    # CT027
                    self.add(
                        sub, "warning", "CT027",
                        "id() used as a cache key: ids are "
                        "memory addresses, reused as soon as "
                        "the object is garbage-collected, so "
                        "an unrelated new object can hit a "
                        "dead object's cache entry and get "
                        "its value back. Key on the object's "
                        "identity through a WeakKeyDictionary, "
                        "or on a real identifier")
                elif short in ("str", "repr") and sub.args and \
                        ("CT028", marker) not in seen:
                    arg = sub.args[0]
                    dictish = isinstance(
                        arg, (ast.Dict, ast.DictComp)) or (
                        isinstance(arg, ast.Name) and
                        set(_tokens(arg.id)) & {
                            "param", "kwarg", "option", "config",
                            "query", "filter", "payload", "dict",
                            "data", "args"})
                    if dictish:
                        seen.add(("CT028", marker))
                        # CT028
                        self.add(
                            sub, "warning", "CT028",
                            "%s() of a dict used as a cache "
                            "key: the string depends on "
                            "insertion order, so the same "
                            "mapping built in a different "
                            "order misses, while different "
                            "values can stringify alike "
                            "(1 and '1', True and 1) and "
                            "collide. Key on a tuple of "
                            "sorted items, or on the "
                            "individual fields"
                            % short)
                elif dotted in ("time.time", "time.monotonic",
                                "datetime.now",
                                "datetime.utcnow",
                                "uuid.uuid4", "os.urandom") or \
                        dotted.split(".")[0] in ("random",
                                                 "secrets"):
                    if ("CT030", marker) not in seen:
                        seen.add(("CT030", marker))
                        # CT030
                        self.add(
                            sub, "warning", "CT030",
                            "cache key includes %s(): a fresh "
                            "value on every call means the key "
                            "never repeats, the cache never "
                            "hits, and -- for a manual dict -- "
                            "it fills with entries that can "
                            "never be read again. Keys must "
                            "be a function of the inputs only; "
                            "put timestamps in the value and "
                            "check them on read" % dotted)
            # CT029: separator-joined string keys collide.
            joined_parts = 0
            has_separator = False
            if isinstance(key, ast.JoinedStr):
                joined_parts = sum(
                    1 for v in key.values
                    if isinstance(v, ast.FormattedValue))
                has_separator = any(
                    isinstance(v, ast.Constant) and
                    isinstance(v.value, str) and
                    any(not ch.isalnum() for ch in v.value)
                    for v in key.values)
            elif isinstance(key, ast.BinOp) and \
                    isinstance(key.op, ast.Add):
                leaves = []

                def flatten(n):
                    if isinstance(n, ast.BinOp) and \
                            isinstance(n.op, ast.Add):
                        flatten(n.left)
                        flatten(n.right)
                    else:
                        leaves.append(n)
                flatten(key)
                joined_parts = sum(
                    1 for leaf in leaves
                    if not isinstance(leaf, ast.Constant))
                has_separator = any(
                    isinstance(leaf, ast.Constant) and
                    isinstance(leaf.value, str) and leaf.value
                    for leaf in leaves)
            if joined_parts >= 2 and has_separator:
                # CT029
                self.add(
                    key, "info", "CT029",
                    "cache key built by joining fields with a "
                    "separator string: ('a-b', 'c') and "
                    "('a', 'b-c') produce the same key, so "
                    "one caller's entry is served to another. "
                    "Key on a tuple of the fields; if the "
                    "backend needs a string, length-prefix "
                    "each field or hash the tuple with a "
                    "stable digest")


def scan_text(text, filename="<stdin>"):
    """Scan Python source *text* and return a list of Finding.

    A file that does not parse yields one ``CT001`` finding
    rather than an exception or a silent skip.
    """
    return _Scanner(text, filename).run()


def scan_file(path):
    """Read and scan one file. Raises OSError if unreadable."""
    with open(path, "rb") as fh:
        raw = fh.read()
    return scan_text(raw.decode("utf-8", errors="replace"),
                     filename=path)


def _collect_paths(paths):
    """Expand directories to their *.py files, recursively."""
    files = []
    errors = []
    for path in paths:
        if path == "-":
            files.append(path)
        elif os.path.isdir(path):
            found = []
            for root, dirs, names in os.walk(path):
                dirs[:] = sorted(d for d in dirs
                                 if d not in SKIP_DIRS)
                for name in sorted(names):
                    if name.endswith(".py"):
                        found.append(os.path.join(root, name))
            if not found:
                errors.append("cache-traps: no *.py files "
                              "under %s" % path)
            files.extend(found)
        elif os.path.isfile(path):
            files.append(path)
        else:
            errors.append(
                "cache-traps: %s: no such file or directory"
                % path)
    return files, errors


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="cache-traps",
        description="Scan Python for caching mistakes that "
                    "run fine and bite later: lru_cache on "
                    "methods pinning self, unbounded caches, "
                    "cached mutable returns shared by every "
                    "caller, @cache on async functions caching "
                    "coroutines, manual dict caches with no "
                    "eviction, cache stampedes, user data "
                    "under a constant key, hash()/id() cache "
                    "keys, non-positive TTLs, pickle-loaded "
                    "cache contents. Exit code: 0 clean (info "
                    "findings don't count), 1 warning or error "
                    "findings, 2 usage problems or unreadable "
                    "files.")
    parser.add_argument("paths", nargs="*", metavar="PATH",
                        help="Python files to scan; a directory "
                             "is scanned recursively for *.py, "
                             "and - reads standard input")
    parser.add_argument("--json", action="store_true",
                        help="machine-readable JSON output")
    parser.add_argument("--format", choices=("text", "json"),
                        default=None, help="output format")
    parser.add_argument("--version", action="version",
                        version="cache-traps " + __version__)
    args = parser.parse_args(argv)
    if not args.paths:
        parser.error("give at least one Python file, directory, "
                     "or - for stdin")
    as_json = args.json or args.format == "json"

    files, errors = _collect_paths(args.paths)
    for message in errors:
        print(message, file=sys.stderr)
    unreadable = bool(errors)

    all_findings = []
    scanned = 0
    for path in files:
        try:
            if path == "-":
                found = scan_text(sys.stdin.read(),
                                  filename="<stdin>")
            else:
                found = scan_file(path)
        except OSError as exc:
            print("cache-traps: %s: %s"
                  % (path, exc.strerror or exc), file=sys.stderr)
            unreadable = True
            continue
        scanned += 1
        all_findings.extend(found)

    counts = {"error": 0, "warning": 0, "info": 0}
    for finding in all_findings:
        counts[finding.severity] += 1

    if as_json:
        print(json.dumps({
            "files": scanned,
            "findings": [f.as_dict() for f in all_findings],
            "summary": counts,
        }, indent=2, ensure_ascii=True))
    else:
        for finding in all_findings:
            print(finding)
        print("cache-traps: %d file(s), %d error(s), %d "
              "warning(s), %d info"
              % (scanned, counts["error"], counts["warning"],
                 counts["info"]))

    if unreadable:
        return 2
    if counts["error"] or counts["warning"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
