# cache-traps

The cache was supposed to be an optimization. Then somebody put
`@lru_cache` on a method, and every instance the process ever
created stayed alive, because the cache lives on the class and
the key holds `self`. Somebody else cached a function that
returns a list, and one caller sorted the list in place, so
every caller after them got the sorted version and nobody could
reproduce it locally. An `async def` got a `@cache`, which
caches coroutine objects rather than results: the second call
returns the same coroutine, already awaited, and raises
`RuntimeError: cannot reuse already awaited coroutine`. A
hand-rolled `_cache = {}` grew quietly for three weeks until
the worker was OOM-killed, because nothing in the file ever
evicted an entry. A cached helper read `current_user` from a
global instead of taking the user id as an argument, so the
first user's dashboard was served to everyone who asked after
them. None of this shows up in a quick test with one user and
three calls. It shows up under load, after a restart, or in
somebody else's session.

The quieter versions are everywhere once you look.
`lru_cache(maxsize=None)` never evicts, and `@cache` is the
same thing with a friendlier name. `lru_cache(maxsize=0)`
disables caching entirely while looking like a bound.
`typed=False` means `1`, `True` and `1.0` share one entry. A
cached generator is exhausted by the first caller and empty
for everyone else. A `cached_property` in a `__slots__` class
without `'__dict__'` raises `TypeError` on first access,
because there is nowhere to store the value. `hash(name)` as a
cache key changes every process restart, because string
hashing is randomized unless `PYTHONHASHSEED` is pinned.
`id(obj)` as a key gets reused by an unrelated object after
garbage collection. A key built as `f"{tenant}-{sku}"` collides
for `("a-b", "c")` and `("a", "b-c")`. A check-then-set dict
cache in threaded or async code lets every concurrent caller
miss at once and stampede the thing the cache was protecting.
Storing a fallback in the cache from an `except` handler turns
a thirty-second outage into a permanently cached wrong answer.
Unpickling cache contents is code execution for anyone who can
write to the cache.

cache-traps parses Python source with the standard library
`ast` module and flags the shapes that produce those bugs,
explaining in plain English what the cache actually does with
the code and what to use instead: a bounded cache or a
`WeakKeyDictionary` for per-instance data, a tuple or
`frozenset` (or a copy) for mutable results, an async-aware
cache for coroutines, a TTL for anything that can go stale,
the user/tenant identity in the key for anything
user-specific, and a lock or a stored `Task` around
check-then-set. Point it at files, a directory, or stdin.
Standard-library Python 3.9+, no dependencies, and it never
imports or executes the code it scans.

It is a focused trap-finder, not a type checker or a linter.
It does not know your types or where your values came from; it
knows names and literal shapes. A decorator called
`lru_cache`, a dict called `_user_cache`, a variable called
`cache_key` and a global called `current_user` are treated as
what they sound like. A cache hiding behind a name like
`store`, a wrapper decorator with a project-specific name, or
a user identity laundered through three helpers is mostly
invisible. The alternative, flagging every dict and every
decorator, would make the tool useless, so the heuristic is
deliberate and documented rather than hidden.
`@lru_cache(maxsize=128)` on a pure module-level function,
`@alru_cache` on an async function, a `TTLCache` with a
positive TTL, and a manual cache with a `pop`-based eviction
are all left alone, because all four are fine.

It's not on PyPI. Install it from GitHub:

```bash
pip install git+https://github.com/Doooo4love/cache-traps
cache-traps pricing_service.py
```

Or clone it and run from the checkout:

```bash
git clone https://github.com/Doooo4love/cache-traps
cd cache-traps
python3 -m cache_traps pricing_service.py
```

## What it looks like

There's a deliberately trap-laden pricing service in
`examples/`. Checking it (output trimmed) gives:

```console
$ cache-traps examples/pricing_service.py
...
examples/pricing_service.py:34:5: warning CT002 cache-on-method: cache decorator on method 'price_for': the cache lives on the class and the key includes 'self', so every instance ever passed in is kept alive by the cache until eviction -- with @cache or maxsize=None that is forever, and even bounded it turns instance lifetime into cache pressure. Cache a module-level function of the plain arguments, use functools.cached_property for per-instance values, or key a WeakKeyDictionary by the instance
...
examples/pricing_service.py:47:1: error CT007 cache-on-async-function: cache decorator on async function 'fetch_rate': the cache stores the coroutine object, not the awaited result, so the second call with the same arguments returns the same coroutine -- already awaited -- and raises RuntimeError: cannot reuse already awaited coroutine. Use an async-aware cache (async-lru's alru_cache) or cache the awaited value in an explicit dict
...
examples/pricing_service.py:55:29: error CT010 cached-reads-request-context: cached function 'dashboard' reads 'current_user' from the surrounding context instead of taking it as an argument: it is not part of the cache key, so the value computed for the first user/request is served to every later caller with the same arguments -- a cross-user data leak, not just a stale read. Pass the user/tenant id in as an argument so it lands in the key
...
cache-traps: 1 file(s), 7 error(s), 13 warning(s), 4 info
```

## Usage

```bash
cache-traps pricing_service.py            # one file
cache-traps a.py b.py                     # several
cache-traps src/                          # a directory: *.py, recursively
cache-traps - < pricing_service.py        # stdin
cache-traps --json pricing_service.py     # machine-readable findings
cache-traps --format json pricing_service.py  # same thing
```

Findings print as `file:line:col: severity CODE rule-id:
explanation`, followed by a one-line summary. Rule codes
(`CT001` and friends) are stable, so a CI baseline can key on
them even if a message is reworded later. Exit codes: 0 if
everything is clean (info findings don't count), 1 if any
warning or error trap was found, 2 for usage problems and
unreadable files. That makes it easy to drop into CI or a
pre-commit hook. A file that does not parse is reported as a
`CT001` finding rather than silently skipped. Directory scans
skip `.git`, `__pycache__`, `venv`/`.venv` and friends.

## What it checks

| Code | Rule | Severity | What it catches |
| --- | --- | --- | --- |
| `CT001` | `syntax-error` | error | The file does not parse, so nothing in it was scanned; reported instead of skipped |
| `CT002` | `cache-on-method` | warning | `@lru_cache`/`@cache` on a method: the cache lives on the class and the key includes `self` (or `cls`), so instances are pinned until eviction, forever if unbounded. Cache a module-level function, use `cached_property`, or key a `WeakKeyDictionary` by the instance. `@staticmethod` is exempt |
| `CT003` | `unbounded-cache` | warning/info | `lru_cache(maxsize=None)` (warning) and bare `@cache` (info, since a closed key space is sometimes deliberate): entries never evict, so an open argument space is a slow memory leak |
| `CT004` | `cached-mutable-return` | warning | A cached function returning a list/dict/set literal or comprehension: every caller gets the same object, so one caller's mutation rewrites the cached value for everyone. Return a tuple/`frozenset`, or a copy |
| `CT005` | `cached-unhashable-annotation` | error | A cached function taking a `list`/`dict`/`set`/`bytearray`-annotated argument: cache keys must be hashable, so the call raises `TypeError`. Accept a tuple/`frozenset` |
| `CT006` | `cached-mutable-default` | error | A cached function with a `[]`/`{}` default: omitting the argument puts the unhashable default in the key and raises `TypeError` before the body runs |
| `CT007` | `cache-on-async-function` | error | `@cache`/`@lru_cache` on `async def` caches the coroutine object, not the result; the second call reuses an awaited coroutine and raises `RuntimeError`. Use `alru_cache` or cache the awaited value |
| `CT008` | `cached-generator` | warning | A cached function that yields or returns a generator expression: the first caller exhausts the one cached generator, later callers iterate nothing. Materialize to a tuple |
| `CT009` | `cached-side-effects` | warning | `print`, logging, `.commit()`, `.save()`, `.post()` and friends inside a cached function: the effect happens only on a cache miss and silently stops for repeated arguments |
| `CT010` | `cached-reads-request-context` | error | A cached function reading `request`/`current_user`/`session`/`g` from the surrounding context instead of taking an id as an argument: it is not in the key, so the first user's value is served to everyone. Pass the user/tenant id in |
| `CT011` | `cached-external-fetch-no-ttl` | warning | A cached function fetching over HTTP or querying a database with no TTL: `lru_cache` entries never expire, only evict, so the value can be stale for the life of the process. `ttl_cache` is exempt |
| `CT012` | `invalid-cache-arguments` | error/warning | `@cache(maxsize=...)` and unknown `lru_cache` kwargs such as `ttl=` (`TypeError` at import), float/str `maxsize`, `maxsize<=0` silently disabling caching, and `maxsize=True` meaning 1 |
| `CT013` | `typed-false-key-collapse` | info | Explicit `typed=False`: `1`, `True` and `1.0` share one cache entry. Only the explicit spelling is flagged, since it reads as a choice |
| `CT014` | `cache-on-class` | warning | A cache decorator on a class memoizes construction: same arguments, same shared mutable instance, pinned for the life of the cache. Fine for genuinely immutable interned values, and then it should say so |
| `CT015` | `cache-property-stacking` | error | `@property` or `@cached_property` stacked with a cache decorator, in either order: the descriptor or the wrapper gets cached instead of the value. `cached_property` alone is almost always the intent |
| `CT016` | `cached-property-mutable` | warning | A `cached_property` returning a list/dict/set: the same object is handed out on every access, so caller mutation sticks. Tuple/`frozenset`, or a copy |
| `CT017` | `cached-property-slots` | error | `cached_property` in a class with `__slots__` and no `'__dict__'`: there is nowhere to store the value and first access raises `TypeError` |
| `CT018` | `cached-property-stale-after-mutation` | warning | A method mutates `self.<state>` and nothing in the class does `del self.<cached_property>`: the cached value keeps describing the old state |
| `CT019` | `ttl-nonpositive` | error | `TTLCache(ttl=0)`, negative TTLs, `@ttl_cache(ttl=0)`: entries expire immediately and the cache never hits, usually a units or config mix-up |
| `CT020` | `cache-constructor-missing-maxsize` | error | `TTLCache()`/`LRUCache()` and friends without `maxsize`: `TypeError`, and the bound is the whole point of the class |
| `CT021` | `manual-cache-no-eviction` | warning | A cache-named dict that is only ever written in this file: no `pop`/`clear`/`popitem`, no `del`, no size check, so it grows per distinct key for the life of the process. Bounded `cachetools` instances are exempt |
| `CT022` | `cache-stampede-no-lock` | warning | Check-then-set on a manual cache in a file that uses threading, with no lock held: concurrent callers all miss and all compute |
| `CT023` | `async-cache-stampede` | warning | The async version: an `await` between the check and the store with no `asyncio.Lock`, so every concurrent caller runs the computation. Store the `Task`, or lock |
| `CT024` | `constant-key-user-data` | error | User/session/profile data stored in a cache under a constant string key: one slot for everybody, so the next user reads the previous one's data. Key by user/session/tenant id |
| `CT025` | `manual-cache-caches-failure` | warning | A fallback value stored in the cache from an `except` handler: a transient failure becomes the cached answer until eviction or expiry |
| `CT026` | `hash-cache-key` | warning | `hash()` building a cache key: string/bytes hashing is randomized per process, so keys change across restarts and workers. Use the value, or a stable `hashlib` digest |
| `CT027` | `id-cache-key` | warning | `id()` as a cache key: ids are reused after garbage collection, so a new object can hit a dead object's entry. `WeakKeyDictionary`, or a real identifier |
| `CT028` | `str-dict-cache-key` | warning | `str(params)` / `str({...})` as a key: insertion order changes the string, and distinct values can stringify alike. Key on sorted items or the fields |
| `CT029` | `joined-string-cache-key` | info | A key joined with a separator, `f"{tenant}-{sku}"`: `("a-b", "c")` and `("a", "b-c")` collide. Key on a tuple; length-prefix or hash if a string is required |
| `CT030` | `volatile-cache-key` | warning | `time.time()`, `uuid4()`, `random`/`secrets` output in a cache key: the key never repeats, the cache never hits, and a manual dict fills with unreadable entries |
| `CT031` | `cache-key-ignores-arguments` | warning | A manual cache keyed on one parameter while the stored value also depends on another: same first argument, different second, first call's entry served. Key on everything that changes the result |
| `CT032` | `pickle-cache-load` | error | `pickle.load`/`loads` (also `marshal`/`dill`/`shelve`) on cache-named data: unpickling is code execution for whoever can write to the cache. Serialize as JSON or another data-only format |
| `CT033` | `disk-cache-no-expiry` | info | `diskcache.Cache`, a cache-named `shelve.open`, or `requests_cache.install_cache` without `expire_after`, with no expiry set anywhere in the file: entries outlive restarts and deploys |
| `CT034` | `mutable-default-cache-dict` | warning | `def get(k, cache={})`: the default dict is created once and shared by every call that omits it, leaking entries between callers and tests. `None` sentinel instead |
| `CT035` | `cached-function-mutates-argument` | warning | A cached function mutating its argument (`append`, item assignment, ...): the caller's object changes under them and later calls key on mutated contents |
| `CT036` | `recursive-cache-tiny-maxsize` | info | A recursive cached function with `maxsize` under 8: subproblems get evicted before reuse and the recursion quietly returns to exponential recomputation |
| `CT037` | `method-cache-clear-clears-all` | info | `self.method.cache_clear()`: a method cache is one cache on the class, so this clears every instance, not just this one |

## What it is not

It is not a cache design review, a profiler, or a substitute
for reading the `functools` and `cachetools` docs. It will not
tell you whether your TTL is right for the data, whether your
hit rate justifies the memory, whether Redis is a better fit
than a local dict, or whether the value you cached should have
been cached at all. It finds the places where the cache is
unbounded when it meant to be bounded, shared when it meant to
be per-user, stale when it meant to be fresh, or crashing on a
shape that looks fine, and explains what each one costs.

## Limitations

Honest ones, so you know where the edges are:

- Detection is name- and shape-based only. It never imports
  or executes scanned code, has no types and no dataflow, and
  follows no imports into other files. The request-context
  and manual-cache rules lean on names hardest: a dict called
  `_cache` is a cache and a dict called `store` is not, a
  global called `current_user` is request context and one
  called `actor` is not. The literal decorator names
  `lru_cache`, `cache`, `ttl_cache`, `memoize` and `cached`
  are recognized even without the import, which is convenient
  for snippets and occasionally wrong for a local function
  that shadows them. A project-specific caching decorator
  with its own name is invisible, along with everything it
  wraps.
- Only literal shapes are second-guessed. A `maxsize`, TTL or
  key arriving via a variable or `**kwargs` is accepted as
  deliberate, even if the value is wrong in another file.
  Mutable returns are caught when the literal or comprehension
  is returned directly; `result = []; ...; return result`
  and `return self.items` are not tracked. The same goes for
  arguments mutated through a helper.
- Context heuristics have edges. The stampede rule treats a
  whole file as threaded if it imports `threading` or
  `concurrent` anywhere, and treats any lock held in the
  function as covering the check-then-set. The
  no-eviction rule looks at one file: eviction in another
  module, or a periodic cleanup task elsewhere, silences
  nothing here, and one `clear()` anywhere in the file
  silences it for that cache. `CT018` fires when any method
  assigns any `self` attribute and the cached property is
  never deleted, even if the attribute is unrelated to the
  cached value; that one is worth a look rather than a
  guarantee.
- Some traps are not reliably detectable by shape and are not
  attempted: a cache key that omits a feature flag or a
  locale, negative caching with a sensible short TTL (which
  looks exactly like `CT025`), a cache that is correct but
  useless because the hit rate is near zero, thundering
  herds across processes sharing a Redis, or a
  `cached_property` on a class whose `__slots__` are defined
  in a parent class in another file. `CT003` on bare `@cache`,
  `CT013`, `CT029`, `CT033`, `CT036` and `CT037` are
  heuristics: a closed key space, a deliberate string key
  with fields that cannot contain the separator, and a
  deliberate full clear are all legitimate, and the rules
  cannot know.
- Other caching libraries are covered only where they share
  shapes: `cachetools` classes and `ttl_cache`, `diskcache`,
  `shelve` and `requests-cache` get their specific rules, and
  `alru_cache` is recognized as async-safe, but Django's cache
  framework, `aiocache`, `cashews` and hand-rolled Redis
  wrappers are only seen through the generic manual-dict and
  key-shape rules.
- Only `*.py` files are picked up when scanning a directory.
  Notebooks and templates have to be extracted first, or
  piped in through stdin.

## Contributing

Issues and pull requests are welcome. A new rule needs a
positive and a negative test, a stable `CT` code (take the
next free number; codes are never reused), and a message that
explains the actual behavior -- what a second caller, a
restart, another user or a garbage collection does with this
code -- plus the fix. Rules that would fire on ordinary
bounded, expiring, per-user-keyed caching will be asked to
narrow themselves by name or shape first; keeping false
positives low is the whole point.

## Development

```bash
python3 -m unittest discover -s tests -v
# or, if you have pytest:
python3 -m pytest tests/
```

MIT licensed.
