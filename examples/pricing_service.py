"""Pricing service -- deliberately trap-laden, do not copy.

Every cache here looks reasonable in a quick test and bites
later: a method cache pinning every instance, a cached list one
caller sorts in place, an async function caching coroutines, a
hand-rolled dict that only grows, one user's dashboard served to
the next user. Run cache-traps on this file to see each one
explained.
"""

import functools
import pickle
import threading
import time

import requests
from cachetools import TTLCache

# Hand-rolled cache: written below, never evicted or expired.
_quote_cache = {}
_lock = threading.Lock()


class PriceBook:
    """One per tenant; the method cache keeps them all alive."""

    def __init__(self, tenant_id, rows):
        self.tenant_id = tenant_id
        self.rows = rows

    # The cache lives on the class and the key holds self, so
    # every PriceBook ever created stays in memory.
    @functools.lru_cache(maxsize=None)
    def price_for(self, sku):
        return self.rows[sku]

    # Every caller gets the same list object out of the cache;
    # the first caller to sort it changes it for everyone.
    @functools.lru_cache(maxsize=128)
    def skus(self):
        return [row["sku"] for row in self.rows]


# @cache stores the coroutine, not the result: the second call
# returns an already-awaited coroutine and raises RuntimeError.
@functools.cache
async def fetch_rate(currency):
    return await _rate_client.get(currency)


# Reads the current user from a global instead of taking the id
# as an argument, so the first user's dashboard is served to all.
@functools.lru_cache(maxsize=256)
def dashboard(region):
    return render_dashboard(current_user, region)


# No TTL on an external fetch: this exchange rate can be served
# stale for the life of the process.
@functools.lru_cache(maxsize=32)
def exchange_rate(pair):
    return requests.get(
        "https://rates.example.com/" + pair).json()["rate"]


# A list annotation can never be a cache key: TypeError.
@functools.lru_cache(maxsize=64)
def total_for(items: list):
    return sum(items)


# typed=False: total(1), total(True) and total(1.0) share an entry.
@functools.lru_cache(maxsize=64, typed=False)
def describe(value):
    return type(value).__name__


def quote(sku, region):
    # Check-then-set with no lock held, in threaded code: every
    # thread that misses computes the quote at once. The key is
    # also only the sku, while the value depends on the region.
    if sku not in _quote_cache:
        _quote_cache[sku] = compute_quote(sku, region)
    return _quote_cache[sku]


def remember_session(user):
    # One constant slot for everybody's session data.
    _quote_cache["current_session"] = user.session_data


def load_warm_cache(path):
    # Unpickling cache contents is code execution for whoever
    # can write to the cache file.
    with open(path, "rb") as fh:
        return pickle.load(fh)


def key_for(params, tenant_id, sku):
    # str(dict) depends on insertion order; hash() changes per
    # process; the joined key collides across field boundaries;
    # and a timestamp in the key means it never repeats.
    cache_key = str(params)
    other_cache_key = hash(sku)
    joined_cache_key = f"{tenant_id}-{sku}"
    fresh_cache_key = f"{sku}:{time.time()}"
    return cache_key, other_cache_key, joined_cache_key, \
        fresh_cache_key


# Entries expire immediately: ttl is in seconds, and 0 is 0.
_recent = TTLCache(maxsize=1000, ttl=0)


class Report:
    __slots__ = ("rows",)

    def __init__(self, rows):
        self.rows = rows

    # cached_property needs an instance __dict__; __slots__
    # without '__dict__' means the first access raises.
    @functools.cached_property
    def summary(self):
        return {"count": len(self.rows)}

    def replace_rows(self, rows):
        # summary is never invalidated after this.
        self.rows = rows
