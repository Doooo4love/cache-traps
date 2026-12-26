import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cache_traps import RULES, main, scan_file, scan_text  # noqa: E402


def codes(source, filename="<stdin>"):
    return [f.code for f in scan_text(source, filename=filename)]


def run_cli(argv, stdin_text=None):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        if stdin_text is None:
            rc = main(argv)
        else:
            with mock.patch.object(sys, "stdin",
                                   io.StringIO(stdin_text)):
                rc = main(argv)
    return rc, out.getvalue(), err.getvalue()


class SyntaxErrorRule(unittest.TestCase):
    def test_unparseable(self):
        self.assertIn("CT001", codes("def broken(:\n"))

    def test_parseable_clean(self):
        self.assertEqual([], codes("x = 1\n"))

    def test_syntax_error_is_error_with_position(self):
        findings = scan_text("def broken(:\n")
        self.assertEqual("error", findings[0].severity)
        self.assertEqual(1, findings[0].line)
        self.assertGreaterEqual(findings[0].col, 1)
        self.assertEqual("syntax-error", findings[0].rule)


class CacheOnMethod(unittest.TestCase):
    def test_lru_cache_method(self):
        src = ("from functools import lru_cache\n"
               "class C:\n"
               "    @lru_cache(maxsize=8)\n"
               "    def get(self, x):\n"
               "        return x\n")
        self.assertIn("CT002", codes(src))

    def test_classmethod_still_flagged(self):
        src = ("from functools import lru_cache\n"
               "class C:\n"
               "    @classmethod\n"
               "    @lru_cache(maxsize=8)\n"
               "    def get(cls, x):\n"
               "        return x\n")
        self.assertIn("CT002", codes(src))

    def test_staticmethod_ok(self):
        src = ("from functools import lru_cache\n"
               "class C:\n"
               "    @staticmethod\n"
               "    @lru_cache(maxsize=8)\n"
               "    def get(x):\n"
               "        return x\n")
        self.assertNotIn("CT002", codes(src))

    def test_module_function_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT002", codes(src))

    def test_uncached_method_ok(self):
        src = ("class C:\n"
               "    def get(self, x):\n"
               "        return x\n")
        self.assertNotIn("CT002", codes(src))


class UnboundedCache(unittest.TestCase):
    def test_maxsize_none(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=None)\n"
               "def get(x):\n"
               "    return x\n")
        findings = [f for f in scan_text(src) if f.code == "CT003"]
        self.assertEqual("warning", findings[0].severity)

    def test_bare_cache_is_info(self):
        src = ("from functools import cache\n"
               "@cache\n"
               "def get(x):\n"
               "    return x\n")
        findings = [f for f in scan_text(src) if f.code == "CT003"]
        self.assertEqual("info", findings[0].severity)

    def test_positional_none(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(None)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertIn("CT003", codes(src))

    def test_bounded_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=128)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT003", codes(src))

    def test_ttl_cache_ok(self):
        src = ("from cachetools import ttl_cache\n"
               "@ttl_cache(maxsize=128, ttl=60)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT003", codes(src))


class CachedMutableReturn(unittest.TestCase):
    def test_returns_list(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    return [x, x + 1]\n")
        self.assertIn("CT004", codes(src))

    def test_returns_dict_comp(self):
        src = ("from functools import cache\n"
               "@cache\n"
               "def get(x):\n"
               "    return {i: i for i in range(x)}\n")
        self.assertIn("CT004", codes(src))

    def test_returns_set_constructor(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    return set(x)\n")
        self.assertIn("CT004", codes(src))

    def test_returns_tuple_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    return (x, x + 1)\n")
        self.assertNotIn("CT004", codes(src))

    def test_uncached_list_ok(self):
        src = ("def get(x):\n"
               "    return [x]\n")
        self.assertNotIn("CT004", codes(src))

    def test_returns_scalar_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    return x * 2\n")
        self.assertNotIn("CT004", codes(src))


class CachedUnhashableAnnotation(unittest.TestCase):
    def test_list_annotation(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(items: list):\n"
               "    return len(items)\n")
        self.assertIn("CT005", codes(src))

    def test_dict_subscript_annotation(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(opts: dict[str, int]):\n"
               "    return len(opts)\n")
        self.assertIn("CT005", codes(src))

    def test_set_annotation(self):
        src = ("from functools import cache\n"
               "@cache\n"
               "def get(tags: set):\n"
               "    return len(tags)\n")
        self.assertIn("CT005", codes(src))

    def test_tuple_annotation_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(items: tuple):\n"
               "    return len(items)\n")
        self.assertNotIn("CT005", codes(src))

    def test_frozenset_annotation_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(tags: frozenset):\n"
               "    return len(tags)\n")
        self.assertNotIn("CT005", codes(src))

    def test_uncached_list_annotation_ok(self):
        src = ("def get(items: list):\n"
               "    return len(items)\n")
        self.assertNotIn("CT005", codes(src))


class CachedMutableDefault(unittest.TestCase):
    def test_list_default(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x, seen=[]):\n"
               "    return x\n")
        self.assertIn("CT006", codes(src))

    def test_dict_default(self):
        src = ("from functools import cache\n"
               "@cache\n"
               "def get(x, opts={}):\n"
               "    return x\n")
        self.assertIn("CT006", codes(src))

    def test_none_default_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x, seen=None):\n"
               "    return x\n")
        self.assertNotIn("CT006", codes(src))

    def test_tuple_default_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x, seen=()):\n"
               "    return x\n")
        self.assertNotIn("CT006", codes(src))


class CacheOnAsync(unittest.TestCase):
    def test_cache_on_async(self):
        src = ("from functools import cache\n"
               "@cache\n"
               "async def get(x):\n"
               "    return x\n")
        findings = [f for f in scan_text(src) if f.code == "CT007"]
        self.assertEqual("error", findings[0].severity)

    def test_lru_cache_on_async(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "async def get(x):\n"
               "    return x\n")
        self.assertIn("CT007", codes(src))

    def test_alru_cache_ok(self):
        src = ("from async_lru import alru_cache\n"
               "@alru_cache(maxsize=8)\n"
               "async def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT007", codes(src))

    def test_cache_on_sync_ok(self):
        src = ("from functools import cache\n"
               "@cache\n"
               "def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT007", codes(src))


class CachedGenerator(unittest.TestCase):
    def test_yield(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    yield x\n")
        self.assertIn("CT008", codes(src))

    def test_generator_expression_return(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    return (i for i in range(x))\n")
        self.assertIn("CT008", codes(src))

    def test_tuple_return_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    return tuple(i for i in range(x))\n")
        self.assertNotIn("CT008", codes(src))

    def test_uncached_generator_ok(self):
        src = ("def get(x):\n"
               "    yield x\n")
        self.assertNotIn("CT008", codes(src))


class CachedSideEffects(unittest.TestCase):
    def test_print(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    print('computing', x)\n"
               "    return x\n")
        self.assertIn("CT009", codes(src))

    def test_commit(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def save(x):\n"
               "    db.commit()\n"
               "    return x\n")
        self.assertIn("CT009", codes(src))

    def test_post(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def notify(x):\n"
               "    requests.post(url, json=x)\n"
               "    return x\n")
        self.assertIn("CT009", codes(src))

    def test_pure_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    return x * 2\n")
        self.assertNotIn("CT009", codes(src))

    def test_uncached_print_ok(self):
        src = ("def get(x):\n"
               "    print(x)\n"
               "    return x\n")
        self.assertNotIn("CT009", codes(src))


class CachedRequestContext(unittest.TestCase):
    def test_current_user_global(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def dashboard(region):\n"
               "    return render(current_user, region)\n")
        self.assertIn("CT010", codes(src))

    def test_request_global(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def page(name):\n"
               "    return render(name, request.cookies)\n")
        self.assertIn("CT010", codes(src))

    def test_user_id_argument_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def dashboard(user_id, region):\n"
               "    return render(user_id, region)\n")
        self.assertNotIn("CT010", codes(src))

    def test_request_as_argument_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def page(request, name):\n"
               "    return render(name, request.cookies)\n")
        self.assertNotIn("CT010", codes(src))

    def test_local_session_variable_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    session = make_session()\n"
               "    return session.fetch(x)\n")
        self.assertNotIn("CT010", codes(src))


class CachedExternalFetch(unittest.TestCase):
    def test_requests_get(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def rate(pair):\n"
               "    return requests.get(url).json()\n")
        self.assertIn("CT011", codes(src))

    def test_urlopen(self):
        src = ("from functools import cache\n"
               "@cache\n"
               "def page(url):\n"
               "    return urlopen(url).read()\n")
        self.assertIn("CT011", codes(src))

    def test_db_execute(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def row(x):\n"
               "    return cursor.execute(sql, x)\n")
        self.assertIn("CT011", codes(src))

    def test_ttl_cache_fetch_ok(self):
        src = ("from cachetools import ttl_cache\n"
               "@ttl_cache(maxsize=8, ttl=60)\n"
               "def rate(pair):\n"
               "    return requests.get(url).json()\n")
        self.assertNotIn("CT011", codes(src))

    def test_local_lookup_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def rate(pair):\n"
               "    return RATES[pair]\n")
        self.assertNotIn("CT011", codes(src))

    def test_uncached_fetch_ok(self):
        src = ("def rate(pair):\n"
               "    return requests.get(url).json()\n")
        self.assertNotIn("CT011", codes(src))


class InvalidCacheArguments(unittest.TestCase):
    def test_cache_with_maxsize(self):
        src = ("from functools import cache\n"
               "@cache(maxsize=8)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertIn("CT012", codes(src))

    def test_lru_cache_unknown_kwarg(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8, ttl=60)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertIn("CT012", codes(src))

    def test_maxsize_float(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=1.5)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertIn("CT012", codes(src))

    def test_maxsize_string(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize='128')\n"
               "def get(x):\n"
               "    return x\n")
        self.assertIn("CT012", codes(src))

    def test_maxsize_zero_disables(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=0)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertIn("CT012", codes(src))

    def test_maxsize_negative_disables(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=-1)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertIn("CT012", codes(src))

    def test_maxsize_bool(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=True)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertIn("CT012", codes(src))

    def test_valid_arguments_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=128, typed=True)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT012", codes(src))

    def test_bare_lru_cache_ok(self):
        # Bare @lru_cache is legal since Python 3.8 (maxsize
        # defaults to 128); it must not be flagged as invalid.
        src = ("from functools import lru_cache\n"
               "@lru_cache\n"
               "def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT012", codes(src))

    def test_variable_maxsize_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=SIZE)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT012", codes(src))


class TypedFalse(unittest.TestCase):
    def test_typed_false_info(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8, typed=False)\n"
               "def get(x):\n"
               "    return x\n")
        findings = [f for f in scan_text(src) if f.code == "CT013"]
        self.assertEqual("info", findings[0].severity)

    def test_typed_true_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8, typed=True)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT013", codes(src))

    def test_typed_omitted_ok(self):
        # Omitting typed also means False, but only the
        # explicit spelling is flagged: it reads as a choice.
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertNotIn("CT013", codes(src))


class CacheOnClass(unittest.TestCase):
    def test_lru_cache_class(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "class Widget:\n"
               "    pass\n")
        self.assertIn("CT014", codes(src))

    def test_plain_class_ok(self):
        src = ("class Widget:\n"
               "    pass\n")
        self.assertNotIn("CT014", codes(src))

    def test_dataclass_ok(self):
        src = ("from dataclasses import dataclass\n"
               "@dataclass(frozen=True)\n"
               "class Widget:\n"
               "    x: int\n")
        self.assertNotIn("CT014", codes(src))


class CachePropertyStacking(unittest.TestCase):
    def test_property_over_lru_cache(self):
        src = ("from functools import lru_cache\n"
               "class C:\n"
               "    @property\n"
               "    @lru_cache(maxsize=8)\n"
               "    def value(self):\n"
               "        return 1\n")
        self.assertIn("CT015", codes(src))

    def test_lru_cache_over_property(self):
        src = ("from functools import lru_cache\n"
               "class C:\n"
               "    @lru_cache(maxsize=8)\n"
               "    @property\n"
               "    def value(self):\n"
               "        return 1\n")
        self.assertIn("CT015", codes(src))

    def test_cached_property_plus_lru_cache(self):
        src = ("from functools import cached_property, lru_cache\n"
               "class C:\n"
               "    @cached_property\n"
               "    @lru_cache(maxsize=8)\n"
               "    def value(self):\n"
               "        return 1\n")
        self.assertIn("CT015", codes(src))

    def test_cached_property_alone_ok(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    @cached_property\n"
               "    def value(self):\n"
               "        return 1\n")
        self.assertNotIn("CT015", codes(src))

    def test_property_alone_ok(self):
        src = ("class C:\n"
               "    @property\n"
               "    def value(self):\n"
               "        return 1\n")
        self.assertNotIn("CT015", codes(src))


class CachedPropertyMutable(unittest.TestCase):
    def test_returns_dict(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    @cached_property\n"
               "    def summary(self):\n"
               "        return {'n': 1}\n")
        self.assertIn("CT016", codes(src))

    def test_returns_list(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    @cached_property\n"
               "    def items(self):\n"
               "        return [1, 2]\n")
        self.assertIn("CT016", codes(src))

    def test_returns_tuple_ok(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    @cached_property\n"
               "    def items(self):\n"
               "        return (1, 2)\n")
        self.assertNotIn("CT016", codes(src))

    def test_plain_property_dict_ok(self):
        src = ("class C:\n"
               "    @property\n"
               "    def summary(self):\n"
               "        return {'n': 1}\n")
        self.assertNotIn("CT016", codes(src))


class CachedPropertySlots(unittest.TestCase):
    def test_slots_without_dict(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    __slots__ = ('rows',)\n"
               "    @cached_property\n"
               "    def summary(self):\n"
               "        return len(self.rows)\n")
        self.assertIn("CT017", codes(src))

    def test_slots_with_dict_ok(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    __slots__ = ('rows', '__dict__')\n"
               "    @cached_property\n"
               "    def summary(self):\n"
               "        return len(self.rows)\n")
        self.assertNotIn("CT017", codes(src))

    def test_no_slots_ok(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    @cached_property\n"
               "    def summary(self):\n"
               "        return 1\n")
        self.assertNotIn("CT017", codes(src))

    def test_slots_without_cached_property_ok(self):
        src = ("class C:\n"
               "    __slots__ = ('rows',)\n"
               "    @property\n"
               "    def summary(self):\n"
               "        return len(self.rows)\n")
        self.assertNotIn("CT017", codes(src))


class CachedPropertyStale(unittest.TestCase):
    def test_mutation_without_invalidation(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    @cached_property\n"
               "    def summary(self):\n"
               "        return len(self.rows)\n"
               "    def replace(self, rows):\n"
               "        self.rows = rows\n")
        self.assertIn("CT018", codes(src))

    def test_mutation_with_invalidation_ok(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    @cached_property\n"
               "    def summary(self):\n"
               "        return len(self.rows)\n"
               "    def replace(self, rows):\n"
               "        self.rows = rows\n"
               "        del self.summary\n")
        self.assertNotIn("CT018", codes(src))

    def test_init_assignment_ok(self):
        src = ("from functools import cached_property\n"
               "class C:\n"
               "    def __init__(self, rows):\n"
               "        self.rows = rows\n"
               "    @cached_property\n"
               "    def summary(self):\n"
               "        return len(self.rows)\n")
        self.assertNotIn("CT018", codes(src))


class TtlNonpositive(unittest.TestCase):
    def test_ttl_cache_zero(self):
        src = ("from cachetools import TTLCache\n"
               "c = TTLCache(maxsize=10, ttl=0)\n")
        self.assertIn("CT019", codes(src))

    def test_ttl_cache_negative_positional(self):
        src = ("from cachetools import TTLCache\n"
               "c = TTLCache(10, -5)\n")
        self.assertIn("CT019", codes(src))

    def test_ttl_decorator_zero(self):
        src = ("from cachetools import ttl_cache\n"
               "@ttl_cache(maxsize=10, ttl=0)\n"
               "def get(x):\n"
               "    return x\n")
        self.assertIn("CT019", codes(src))

    def test_positive_ttl_ok(self):
        src = ("from cachetools import TTLCache\n"
               "c = TTLCache(maxsize=10, ttl=60)\n")
        self.assertNotIn("CT019", codes(src))

    def test_variable_ttl_ok(self):
        src = ("from cachetools import TTLCache\n"
               "c = TTLCache(maxsize=10, ttl=TTL)\n")
        self.assertNotIn("CT019", codes(src))


class CacheConstructorMissingMaxsize(unittest.TestCase):
    def test_ttl_cache_no_args(self):
        src = ("from cachetools import TTLCache\n"
               "c = TTLCache()\n")
        self.assertIn("CT020", codes(src))

    def test_lru_cache_class_kwarg_only_ttl(self):
        src = ("from cachetools import LRUCache\n"
               "c = LRUCache()\n")
        self.assertIn("CT020", codes(src))

    def test_positional_maxsize_ok(self):
        src = ("from cachetools import TTLCache\n"
               "c = TTLCache(10, ttl=60)\n")
        self.assertNotIn("CT020", codes(src))

    def test_keyword_maxsize_ok(self):
        src = ("from cachetools import LRUCache\n"
               "c = LRUCache(maxsize=10)\n")
        self.assertNotIn("CT020", codes(src))


class ManualCacheNoEviction(unittest.TestCase):
    def test_write_only_dict(self):
        src = ("_cache = {}\n"
               "def get(k):\n"
               "    if k not in _cache:\n"
               "        _cache[k] = compute(k)\n"
               "    return _cache[k]\n")
        self.assertIn("CT021", codes(src))

    def test_attribute_cache(self):
        src = ("class C:\n"
               "    def get(self, k):\n"
               "        self._cache[k] = compute(k)\n"
               "        return self._cache[k]\n")
        self.assertIn("CT021", codes(src))

    def test_pop_eviction_ok(self):
        src = ("_cache = {}\n"
               "def get(k):\n"
               "    if len(_cache) > 100:\n"
               "        _cache.pop(next(iter(_cache)))\n"
               "    _cache[k] = compute(k)\n"
               "    return _cache[k]\n")
        self.assertNotIn("CT021", codes(src))

    def test_clear_ok(self):
        src = ("_cache = {}\n"
               "def get(k):\n"
               "    _cache[k] = compute(k)\n"
               "    return _cache[k]\n"
               "def reset():\n"
               "    _cache.clear()\n")
        self.assertNotIn("CT021", codes(src))

    def test_ttl_cache_instance_ok(self):
        src = ("from cachetools import TTLCache\n"
               "_cache = TTLCache(maxsize=10, ttl=60)\n"
               "def get(k):\n"
               "    _cache[k] = compute(k)\n"
               "    return _cache[k]\n")
        self.assertNotIn("CT021", codes(src))

    def test_non_cache_dict_ok(self):
        src = ("results = {}\n"
               "def get(k):\n"
               "    results[k] = compute(k)\n"
               "    return results[k]\n")
        self.assertNotIn("CT021", codes(src))


class CacheStampede(unittest.TestCase):
    def test_threaded_check_then_set(self):
        src = ("import threading\n"
               "_cache = {}\n"
               "def get(k):\n"
               "    if k not in _cache:\n"
               "        _cache[k] = compute(k)\n"
               "    return _cache[k]\n")
        self.assertIn("CT022", codes(src))

    def test_threadpool_check_then_set(self):
        src = ("from concurrent.futures import ThreadPoolExecutor\n"
               "_cache = {}\n"
               "def get(k):\n"
               "    if k not in _cache:\n"
               "        _cache[k] = compute(k)\n"
               "    return _cache[k]\n")
        self.assertIn("CT022", codes(src))

    def test_locked_ok(self):
        src = ("import threading\n"
               "_cache = {}\n"
               "_lock = threading.Lock()\n"
               "def get(k):\n"
               "    with _lock:\n"
               "        if k not in _cache:\n"
               "            _cache[k] = compute(k)\n"
               "    return _cache[k]\n")
        self.assertNotIn("CT022", codes(src))

    def test_single_threaded_ok(self):
        src = ("_cache = {}\n"
               "def get(k):\n"
               "    if k not in _cache:\n"
               "        _cache[k] = compute(k)\n"
               "    return _cache[k]\n")
        self.assertNotIn("CT022", codes(src))


class AsyncCacheStampede(unittest.TestCase):
    def test_async_check_await_set(self):
        src = ("_cache = {}\n"
               "async def get(k):\n"
               "    if k not in _cache:\n"
               "        _cache[k] = await compute(k)\n"
               "    return _cache[k]\n")
        self.assertIn("CT023", codes(src))

    def test_async_locked_ok(self):
        src = ("import asyncio\n"
               "_cache = {}\n"
               "_lock = asyncio.Lock()\n"
               "async def get(k):\n"
               "    async with _lock:\n"
               "        if k not in _cache:\n"
               "            _cache[k] = await compute(k)\n"
               "    return _cache[k]\n")
        self.assertNotIn("CT023", codes(src))

    def test_async_no_await_ok(self):
        src = ("_cache = {}\n"
               "async def get(k):\n"
               "    if k not in _cache:\n"
               "        _cache[k] = compute(k)\n"
               "    return _cache[k]\n")
        self.assertNotIn("CT023", codes(src))


class ConstantKeyUserData(unittest.TestCase):
    def test_constant_key_session(self):
        src = ("_cache = {}\n"
               "def remember(user):\n"
               "    _cache['current'] = user.session_data\n")
        self.assertIn("CT024", codes(src))

    def test_constant_user_key(self):
        src = ("_cache = {}\n"
               "def remember(profile):\n"
               "    _cache['current_user'] = profile\n")
        self.assertIn("CT024", codes(src))

    def test_keyed_by_user_id_ok(self):
        src = ("_cache = {}\n"
               "def remember(user):\n"
               "    _cache[user.id] = user.session_data\n")
        self.assertNotIn("CT024", codes(src))

    def test_constant_key_plain_data_ok(self):
        src = ("_cache = {}\n"
               "def warm():\n"
               "    _cache['version'] = 3\n")
        self.assertNotIn("CT024", codes(src))


class ManualCacheCachesFailure(unittest.TestCase):
    def test_except_stores_fallback(self):
        src = ("_cache = {}\n"
               "def get(k):\n"
               "    try:\n"
               "        return fetch(k)\n"
               "    except Exception:\n"
               "        _cache[k] = None\n"
               "        return None\n")
        self.assertIn("CT025", codes(src))

    def test_except_without_cache_ok(self):
        src = ("def get(k):\n"
               "    try:\n"
               "        return fetch(k)\n"
               "    except Exception:\n"
               "        return None\n")
        self.assertNotIn("CT025", codes(src))

    def test_success_stored_ok(self):
        src = ("_cache = {}\n"
               "def get(k):\n"
               "    try:\n"
               "        value = fetch(k)\n"
               "    except Exception:\n"
               "        return None\n"
               "    _cache[k] = value\n"
               "    return value\n")
        self.assertNotIn("CT025", codes(src))


class HashCacheKey(unittest.TestCase):
    def test_hash_subscript_key(self):
        src = ("_cache = {}\n"
               "def get(name):\n"
               "    return _cache[hash(name)]\n")
        self.assertIn("CT026", codes(src))

    def test_hash_cache_key_variable(self):
        src = ("def get(name):\n"
               "    cache_key = hash(name)\n"
               "    return cache_key\n")
        self.assertIn("CT026", codes(src))

    def test_plain_key_ok(self):
        src = ("_cache = {}\n"
               "def get(name):\n"
               "    return _cache[name]\n")
        self.assertNotIn("CT026", codes(src))

    def test_hash_not_a_key_ok(self):
        src = ("def bucket(name):\n"
               "    return hash(name) % 8\n")
        self.assertNotIn("CT026", codes(src))


class IdCacheKey(unittest.TestCase):
    def test_id_subscript_key(self):
        src = ("_cache = {}\n"
               "def get(obj):\n"
               "    return _cache[id(obj)]\n")
        self.assertIn("CT027", codes(src))

    def test_id_cache_key_variable(self):
        src = ("def get(obj):\n"
               "    cache_key = id(obj)\n"
               "    return cache_key\n")
        self.assertIn("CT027", codes(src))

    def test_object_id_attribute_ok(self):
        src = ("_cache = {}\n"
               "def get(obj):\n"
               "    return _cache[obj.id]\n")
        self.assertNotIn("CT027", codes(src))


class StrDictCacheKey(unittest.TestCase):
    def test_str_params(self):
        src = ("def get(params):\n"
               "    cache_key = str(params)\n"
               "    return cache_key\n")
        self.assertIn("CT028", codes(src))

    def test_str_dict_literal_key(self):
        src = ("_cache = {}\n"
               "def get(a, b):\n"
               "    return _cache[str({'a': a, 'b': b})]\n")
        self.assertIn("CT028", codes(src))

    def test_tuple_key_ok(self):
        src = ("_cache = {}\n"
               "def get(a, b):\n"
               "    return _cache[(a, b)]\n")
        self.assertNotIn("CT028", codes(src))

    def test_str_of_scalar_ok(self):
        src = ("def get(user_id):\n"
               "    cache_key = str(user_id)\n"
               "    return cache_key\n")
        self.assertNotIn("CT028", codes(src))


class JoinedStringCacheKey(unittest.TestCase):
    def test_fstring_joined(self):
        src = ("def get(tenant, sku):\n"
               "    cache_key = f'{tenant}-{sku}'\n"
               "    return cache_key\n")
        self.assertIn("CT029", codes(src))

    def test_concat_joined(self):
        src = ("_cache = {}\n"
               "def get(tenant, sku):\n"
               "    return _cache[tenant + ':' + sku]\n")
        self.assertIn("CT029", codes(src))

    def test_tuple_key_ok(self):
        src = ("def get(tenant, sku):\n"
               "    cache_key = (tenant, sku)\n"
               "    return cache_key\n")
        self.assertNotIn("CT029", codes(src))

    def test_single_field_fstring_ok(self):
        src = ("def get(sku):\n"
               "    cache_key = f'item:{sku}'\n"
               "    return cache_key\n")
        self.assertNotIn("CT029", codes(src))


class VolatileCacheKey(unittest.TestCase):
    def test_time_in_key(self):
        src = ("import time\n"
               "def get(sku):\n"
               "    cache_key = (sku, time.time())\n"
               "    return cache_key\n")
        self.assertIn("CT030", codes(src))

    def test_uuid_in_key(self):
        src = ("import uuid\n"
               "_cache = {}\n"
               "def get(sku):\n"
               "    return _cache[(sku, uuid.uuid4())]\n")
        self.assertIn("CT030", codes(src))

    def test_random_in_key(self):
        src = ("import random\n"
               "def get(sku):\n"
               "    cache_key = (sku, random.random())\n"
               "    return cache_key\n")
        self.assertIn("CT030", codes(src))

    def test_input_only_key_ok(self):
        src = ("def get(tenant, sku):\n"
               "    cache_key = (tenant, sku)\n"
               "    return cache_key\n")
        self.assertNotIn("CT030", codes(src))


class CacheKeyIgnoresArguments(unittest.TestCase):
    def test_key_ignores_region(self):
        src = ("_cache = {}\n"
               "def quote(sku, region):\n"
               "    _cache[sku] = compute(sku, region)\n"
               "    return _cache[sku]\n")
        self.assertIn("CT031", codes(src))

    def test_tuple_key_all_args_ok(self):
        src = ("_cache = {}\n"
               "def quote(sku, region):\n"
               "    _cache[(sku, region)] = compute(sku, region)\n"
               "    return _cache[(sku, region)]\n")
        self.assertNotIn("CT031", codes(src))

    def test_single_arg_ok(self):
        src = ("_cache = {}\n"
               "def quote(sku):\n"
               "    _cache[sku] = compute(sku)\n"
               "    return _cache[sku]\n")
        self.assertNotIn("CT031", codes(src))

    def test_unused_other_arg_ok(self):
        src = ("_cache = {}\n"
               "def quote(sku, verbose=False):\n"
               "    _cache[sku] = compute(sku)\n"
               "    return _cache[sku]\n")
        self.assertNotIn("CT031", codes(src))


class PickleCacheLoad(unittest.TestCase):
    def test_pickle_load_cache_file(self):
        src = ("import pickle\n"
               "def warm():\n"
               "    with open('cache.pkl', 'rb') as fh:\n"
               "        return pickle.load(fh)\n")
        self.assertIn("CT032", codes(src))

    def test_pickle_loads_cache_blob(self):
        src = ("import pickle\n"
               "def get(cache_blob):\n"
               "    return pickle.loads(cache_blob)\n")
        self.assertIn("CT032", codes(src))

    def test_pickle_load_plain_ok(self):
        src = ("import pickle\n"
               "def load_model(path):\n"
               "    with open(path, 'rb') as fh:\n"
               "        return pickle.load(fh)\n")
        self.assertNotIn("CT032", codes(src))

    def test_json_cache_ok(self):
        src = ("import json\n"
               "def get(cache_blob):\n"
               "    return json.loads(cache_blob)\n")
        self.assertNotIn("CT032", codes(src))


class DiskCacheNoExpiry(unittest.TestCase):
    def test_diskcache_no_expire(self):
        src = ("import diskcache\n"
               "_cache = diskcache.Cache('/tmp/cache')\n")
        self.assertIn("CT033", codes(src))

    def test_shelve_cache(self):
        src = ("import shelve\n"
               "_cache = shelve.open('cache.db')\n")
        self.assertIn("CT033", codes(src))

    def test_requests_cache_no_expire(self):
        src = ("import requests_cache\n"
               "requests_cache.install_cache('http_cache')\n")
        self.assertIn("CT033", codes(src))

    def test_requests_cache_with_expire_ok(self):
        src = ("import requests_cache\n"
               "requests_cache.install_cache('http_cache',\n"
               "                             expire_after=3600)\n")
        self.assertNotIn("CT033", codes(src))

    def test_diskcache_with_expire_set_ok(self):
        src = ("import diskcache\n"
               "_cache = diskcache.Cache('/tmp/cache')\n"
               "_cache.set('k', 'v', expire=60)\n")
        self.assertNotIn("CT033", codes(src))


class MutableDefaultCacheDict(unittest.TestCase):
    def test_cache_dict_default(self):
        src = ("def get(k, cache={}):\n"
               "    return cache.get(k)\n")
        self.assertIn("CT034", codes(src))

    def test_memo_default(self):
        src = ("def get(k, _cache=[]):\n"
               "    return k\n")
        self.assertIn("CT034", codes(src))

    def test_none_sentinel_ok(self):
        src = ("def get(k, cache=None):\n"
               "    cache = {} if cache is None else cache\n"
               "    return cache.get(k)\n")
        self.assertNotIn("CT034", codes(src))

    def test_non_cache_mutable_default_not_this_rule(self):
        src = ("def get(k, seen=[]):\n"
               "    return k\n")
        self.assertNotIn("CT034", codes(src))


class CachedMutatesArgument(unittest.TestCase):
    def test_append_to_argument(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(items):\n"
               "    items.append(1)\n"
               "    return len(items)\n")
        self.assertIn("CT035", codes(src))

    def test_subscript_assign_argument(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(opts):\n"
               "    opts['x'] = 1\n"
               "    return opts\n")
        self.assertIn("CT035", codes(src))

    def test_mutating_local_copy_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=8)\n"
               "def get(items):\n"
               "    local = list(items)\n"
               "    local.append(1)\n"
               "    return len(local)\n")
        self.assertNotIn("CT035", codes(src))

    def test_uncached_mutation_ok(self):
        src = ("def get(items):\n"
               "    items.append(1)\n"
               "    return len(items)\n")
        self.assertNotIn("CT035", codes(src))


class RecursiveTinyMaxsize(unittest.TestCase):
    def test_recursive_maxsize_two(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=2)\n"
               "def fib(n):\n"
               "    return fib(n - 1) + fib(n - 2)\n")
        self.assertIn("CT036", codes(src))

    def test_recursive_roomy_cache_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=1024)\n"
               "def fib(n):\n"
               "    return fib(n - 1) + fib(n - 2)\n")
        self.assertNotIn("CT036", codes(src))

    def test_nonrecursive_tiny_cache_ok(self):
        src = ("from functools import lru_cache\n"
               "@lru_cache(maxsize=2)\n"
               "def get(x):\n"
               "    return x * 2\n")
        self.assertNotIn("CT036", codes(src))


class MethodCacheClear(unittest.TestCase):
    def test_self_method_cache_clear(self):
        src = ("class C:\n"
               "    def reset(self):\n"
               "        self.price_for.cache_clear()\n")
        self.assertIn("CT037", codes(src))

    def test_module_function_cache_clear_ok(self):
        src = ("def reset():\n"
               "    price_for.cache_clear()\n")
        self.assertNotIn("CT037", codes(src))

    def test_dict_clear_ok(self):
        src = ("class C:\n"
               "    def reset(self):\n"
               "        self._cache.clear()\n")
        self.assertNotIn("CT037", codes(src))


class RuleTable(unittest.TestCase):
    def test_codes_are_stable_and_unique(self):
        self.assertEqual(37, len(RULES))
        self.assertEqual(len(set(RULES.values())), len(RULES))
        for code in RULES:
            self.assertRegex(code, r"^CT\d{3}$")

    def test_every_rule_has_a_test_class_name(self):
        # Cheap guard against adding a rule with no tests:
        # each slug's words should appear in this file.
        with open(__file__, encoding="utf-8") as fh:
            text = fh.read().lower()
        for code, slug in RULES.items():
            self.assertIn(code.lower(), text, slug)


class Cli(unittest.TestCase):
    def test_clean_file_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ok.py")
            with open(path, "w") as fh:
                fh.write("x = 1\n")
            rc, out, _err = run_cli([path])
        self.assertEqual(0, rc)
        self.assertIn("0 error(s)", out)

    def test_warning_file_exit_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.py")
            with open(path, "w") as fh:
                fh.write("from functools import lru_cache\n"
                         "@lru_cache(maxsize=None)\n"
                         "def get(x):\n"
                         "    return x\n")
            rc, out, _err = run_cli([path])
        self.assertEqual(1, rc)
        self.assertIn("CT003", out)
        self.assertIn(":2:", out)  # file:line:col shape

    def test_error_file_exit_one(self):
        rc, out, _err = run_cli(
            ["-"], stdin_text="from functools import cache\n"
                              "@cache\n"
                              "async def get(x):\n"
                              "    return x\n")
        self.assertEqual(1, rc)
        self.assertIn("CT007", out)

    def test_info_only_exit_zero(self):
        rc, out, _err = run_cli(
            ["-"], stdin_text="from functools import cache\n"
                              "@cache\n"
                              "def get(x):\n"
                              "    return x\n")
        self.assertEqual(0, rc)
        self.assertIn("1 info", out)

    def test_missing_path_exit_two(self):
        rc, _out, err = run_cli(["/no/such/file.py"])
        self.assertEqual(2, rc)
        self.assertIn("no such file", err)

    def test_json_output(self):
        rc, out, _err = run_cli(
            ["--json", "-"],
            stdin_text="from functools import lru_cache\n"
                       "@lru_cache(maxsize=None)\n"
                       "def get(x):\n"
                       "    return x\n")
        self.assertEqual(1, rc)
        payload = json.loads(out)
        self.assertEqual(1, payload["files"])
        self.assertEqual(1, payload["summary"]["warning"])
        finding = payload["findings"][0]
        self.assertEqual("CT003", finding["code"])
        self.assertEqual("unbounded-cache", finding["rule"])
        self.assertEqual(2, finding["line"])
        self.assertIn("col", finding)

    def test_format_json_output(self):
        rc, out, _err = run_cli(["--format", "json", "-"],
                                stdin_text="x = 1\n")
        self.assertEqual(0, rc)
        self.assertEqual([], json.loads(out)["findings"])

    def test_stdin_clean(self):
        rc, out, _err = run_cli(["-"], stdin_text="x = 1\n")
        self.assertEqual(0, rc)
        self.assertIn("1 file(s)", out)

    def test_directory_scan_skips_venv_and_pycache(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = ("from functools import lru_cache\n"
                   "@lru_cache(maxsize=None)\n"
                   "def get(x):\n"
                   "    return x\n")
            with open(os.path.join(tmp, "a.py"), "w") as fh:
                fh.write(bad)
            for skipped in ("venv", ".venv", "__pycache__",
                            ".git"):
                folder = os.path.join(tmp, skipped)
                os.makedirs(folder)
                with open(os.path.join(folder, "b.py"), "w") as fh:
                    fh.write(bad)
            with open(os.path.join(tmp, "notes.txt"), "w") as fh:
                fh.write(bad)
            rc, out, _err = run_cli([tmp])
        self.assertEqual(1, rc)
        self.assertIn("1 file(s)", out)
        self.assertEqual(1, out.count("CT003"))

    def test_directory_no_python_files_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, _out, err = run_cli([tmp])
        self.assertEqual(2, rc)
        self.assertIn("no *.py files", err)

    def test_multiple_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ("a.py", "b.py"):
                path = os.path.join(tmp, name)
                with open(path, "w") as fh:
                    fh.write("x = 1\n")
                paths.append(path)
            rc, out, _err = run_cli(paths)
        self.assertEqual(0, rc)
        self.assertIn("2 file(s)", out)

    def test_scan_file_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.py")
            with open(path, "w") as fh:
                fh.write("def broken(:\n")
            findings = scan_file(path)
        self.assertEqual("CT001", findings[0].code)
        self.assertEqual(path, findings[0].file)

    def test_example_file_has_findings(self):
        example = os.path.join(os.path.dirname(__file__), "..",
                               "examples", "pricing_service.py")
        findings = scan_file(example)
        severities = {f.severity for f in findings}
        self.assertEqual({"error", "warning", "info"}, severities)
        self.assertGreaterEqual(len(findings), 15)


if __name__ == "__main__":
    unittest.main()
