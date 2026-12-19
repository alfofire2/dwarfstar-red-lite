"""dev86: reference solutions of the tasks in agent_tasks_xhard.py.

SOLUTIONS maps a task id to {relative path: full file text}: the files to write on top of the task's fixture so
that its hidden check passes with the full score. Only `agent_tasks_xhard.py --selftest` (and --extract --solved)
reads this; nothing here is ever written into the directory an agent works in.
"""
from __future__ import annotations

SOLUTIONS: dict[str, dict[str, str]] = {
    # ==================== interp ====================
    'interp': {
        'interp.py': r'''"""Rill interpreter: run(source) -> str. See spec.md."""
import sys
import threading

KEYWORDS = {"let", "fn", "return", "if", "else", "while", "for", "in", "and", "or", "not", "true", "false", "nil"}
TWO = {"==", "!=", "<=", ">=", ".."}
ONE = set("+-*/%<>=(){}[],;")
ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}
MAX_DEPTH = 10000


class RillError(Exception):
    def __init__(self, line, message):
        super().__init__(message)
        self.line = line
        self.message = message


class ReturnSignal(Exception):
    def __init__(self, value):
        self.value = value


def tokenize(src):
    """-> list of (kind, value, line); a lexical error ends the list with a 'bad' token."""
    toks = []
    i, line, n = 0, 1, len(src)
    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            i += 1
        elif c in " \t\r":
            i += 1
        elif c == "#":
            while i < n and src[i] != "\n":
                i += 1
        elif "0" <= c <= "9":
            j = i
            while j < n and "0" <= src[j] <= "9":
                j += 1
            toks.append(("int", int(src[i:j]), line))
            i = j
        elif c == '"':
            j = i + 1
            out = []
            ok = False
            while j < n and src[j] != "\n":
                if src[j] == '"':
                    ok = True
                    break
                if src[j] == "\\":
                    if j + 1 < n and src[j + 1] in ESCAPES:
                        out.append(ESCAPES[src[j + 1]])
                        j += 2
                        continue
                    break
                out.append(src[j])
                j += 1
            if not ok:
                toks.append(("bad", None, line))
                return toks
            toks.append(("str", "".join(out), line))
            i = j + 1
        elif c == "_" or "a" <= c <= "z" or "A" <= c <= "Z":
            j = i
            while j < n and (src[j] == "_" or "a" <= src[j] <= "z" or "A" <= src[j] <= "Z" or "0" <= src[j] <= "9"):
                j += 1
            word = src[i:j]
            toks.append(("kw" if word in KEYWORDS else "name", word, line))
            i = j
        elif src[i:i + 2] in TWO:
            toks.append(("op", src[i:i + 2], line))
            i += 2
        elif c in ONE:
            toks.append(("op", c, line))
            i += 1
        else:
            toks.append(("bad", None, line))
            return toks
    toks.append(("eof", None, toks[-1][2] if toks else 1))
    return toks


class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.pos = 0

    def peek(self):
        return self.toks[self.pos]

    def fail(self):
        raise RillError(self.toks[self.pos][2], "syntax error")

    def at(self, kind, value=None):
        t = self.toks[self.pos]
        return t[0] == kind and (value is None or t[1] == value)

    def take(self, kind, value=None):
        if not self.at(kind, value):
            self.fail()
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def program(self):
        stmts = []
        while not self.at("eof"):
            stmts.append(self.statement())
        return stmts

    def block(self):
        self.take("op", "{")
        stmts = []
        while not self.at("op", "}"):
            if self.at("eof"):
                self.fail()
            stmts.append(self.statement())
        self.take("op", "}")
        return stmts

    def params(self):
        self.take("op", "(")
        names = []
        if not self.at("op", ")"):
            while True:
                if self.at("name") and self.peek()[1] in names:
                    self.fail()
                names.append(self.take("name")[1])
                if not self.at("op", ","):
                    break
                self.take("op", ",")
        self.take("op", ")")
        return names

    def statement(self):
        t = self.peek()
        if t[0] == "kw":
            if t[1] == "let":
                self.pos += 1
                name = self.take("name")
                self.take("op", "=")
                e = self.expr()
                self.take("op", ";")
                return ("let", name[1], e, name[2])
            if t[1] == "fn" and self.toks[self.pos + 1][0] == "name":
                self.pos += 1
                name = self.take("name")
                params = self.params()
                return ("let", name[1], ("fn", name[1], params, self.block()), name[2])
            if t[1] == "return":
                self.pos += 1
                e = None if self.at("op", ";") else self.expr()
                self.take("op", ";")
                return ("return", e)
            if t[1] == "if":
                arms = []
                while True:
                    line = self.take("kw", "if")[2]
                    cond = self.expr()
                    arms.append((cond, self.block(), line))
                    if not self.at("kw", "else"):
                        return ("if", arms, None)
                    self.pos += 1
                    if not self.at("kw", "if"):
                        return ("if", arms, self.block())
            if t[1] == "while":
                self.pos += 1
                cond = self.expr()
                return ("while", cond, self.block(), t[2])
            if t[1] == "for":
                self.pos += 1
                name = self.take("name")[1]
                self.take("kw", "in")
                a = self.expr()
                self.take("op", "..")
                b = self.expr()
                return ("for", name, a, b, self.block(), t[2])
        e = self.expr()
        if self.at("op", "="):
            if e[0] not in ("name", "index"):
                self.fail()
            self.pos += 1
            v = self.expr()
            self.take("op", ";")
            if e[0] == "name":
                return ("assign", e[1], v, e[2])
            return ("setindex", e[1], e[2], v, e[3])
        self.take("op", ";")
        return ("expr", e)

    def expr(self):
        left = self.and_expr()
        while self.at("kw", "or"):
            line = self.take("kw")[2]
            left = ("logic", "or", left, self.and_expr(), line)
        return left

    def and_expr(self):
        left = self.not_expr()
        while self.at("kw", "and"):
            line = self.take("kw")[2]
            left = ("logic", "and", left, self.not_expr(), line)
        return left

    def not_expr(self):
        if self.at("kw", "not"):
            line = self.take("kw")[2]
            return ("not", self.not_expr(), line)
        left = self.sum()
        t = self.peek()
        if t[0] == "op" and t[1] in ("==", "!=", "<", "<=", ">", ">="):
            self.pos += 1
            return ("bin", t[1], left, self.sum(), t[2])
        return left

    def sum(self):
        left = self.term()
        while self.at("op", "+") or self.at("op", "-"):
            t = self.take("op")
            left = ("bin", t[1], left, self.term(), t[2])
        return left

    def term(self):
        left = self.unary()
        while self.at("op", "*") or self.at("op", "/") or self.at("op", "%"):
            t = self.take("op")
            left = ("bin", t[1], left, self.unary(), t[2])
        return left

    def unary(self):
        if self.at("op", "-"):
            line = self.take("op")[2]
            return ("neg", self.unary(), line)
        e = self.primary()
        while True:
            if self.at("op", "("):
                line = self.take("op")[2]
                args = []
                if not self.at("op", ")"):
                    args.append(self.expr())
                    while self.at("op", ","):
                        self.pos += 1
                        args.append(self.expr())
                self.take("op", ")")
                e = ("call", e, args, line)
            elif self.at("op", "["):
                line = self.take("op")[2]
                idx = self.expr()
                self.take("op", "]")
                e = ("index", e, idx, line)
            else:
                return e

    def primary(self):
        t = self.peek()
        self.pos += 1
        if t[0] == "int" or t[0] == "str":
            return ("lit", t[1])
        if t[0] == "name":
            return ("name", t[1], t[2])
        if t[0] == "kw":
            if t[1] in ("true", "false"):
                return ("lit", t[1] == "true")
            if t[1] == "nil":
                return ("lit", None)
            if t[1] == "fn":
                params = self.params()
                return ("fn", None, params, self.block())
        if t[0] == "op":
            if t[1] == "(":
                e = self.expr()
                self.take("op", ")")
                return e
            if t[1] == "[":
                items = []
                if not self.at("op", "]"):
                    items.append(self.expr())
                    while self.at("op", ","):
                        self.pos += 1
                        items.append(self.expr())
                self.take("op", "]")
                return ("list", items)
        self.pos -= 1
        self.fail()


class Env:
    __slots__ = ("vars", "parent")

    def __init__(self, parent):
        self.vars = {}
        self.parent = parent


class Function:
    __slots__ = ("name", "params", "body", "env")

    def __init__(self, name, params, body, env):
        self.name, self.params, self.body, self.env = name, params, body, env


class Builtin:
    __slots__ = ("name", "arity")

    def __init__(self, name, arity):
        self.name, self.arity = name, arity


def type_name(v):
    if v is None:
        return "nil"
    t = type(v)
    return {bool: "bool", int: "int", str: "string", list: "list"}.get(t, "function")


def quoted(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") + '"'


def display(v, inner=False):
    if v is None:
        return "nil"
    t = type(v)
    if t is bool:
        return "true" if v else "false"
    if t is int:
        return str(v)
    if t is str:
        return quoted(v) if inner else v
    if t is list:
        return "[" + ", ".join(display(x, True) for x in v) + "]"
    return "<fn %s>" % v.name if v.name else "<fn>"


def equal(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is list:
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (Function, Builtin)):
        return a is b
    return a == b


class Interp:
    def __init__(self):
        self.out = []
        self.depth = 0
        self.builtins = Env(None)
        for name, arity in (("print", None), ("str", 1), ("len", 1), ("push", 2), ("int", 1)):
            self.builtins.vars[name] = Builtin(name, arity)

    def run(self, stmts):
        env = Env(self.builtins)
        try:
            self.block(stmts, env)
        except ReturnSignal:
            pass

    def block(self, stmts, env):
        for s in stmts:
            kind = s[0]
            if kind == "expr":
                self.eval(s[1], env)
            elif kind == "let":
                value = self.eval(s[2], env)
                if s[1] in env.vars:
                    raise RillError(s[3], "'%s' is already defined" % s[1])
                env.vars[s[1]] = value
            elif kind == "assign":
                value = self.eval(s[2], env)
                e = env
                while e is not None and s[1] not in e.vars:
                    e = e.parent
                if e is None:
                    raise RillError(s[3], "undefined variable '%s'" % s[1])
                e.vars[s[1]] = value
            elif kind == "setindex":
                target = self.eval(s[1], env)
                idx = self.eval(s[2], env)
                value = self.eval(s[3], env)
                if type(target) is not list:
                    raise RillError(s[4], "cannot assign into " + type_name(target))
                self.check_index(target, idx, s[4])
                target[idx] = value
            elif kind == "if":
                for cond, body, line in s[1]:
                    c = self.eval(cond, env)
                    if type(c) is not bool:
                        raise RillError(line, "condition must be bool, got " + type_name(c))
                    if c:
                        self.block(body, Env(env))
                        break
                else:
                    if s[2] is not None:
                        self.block(s[2], Env(env))
            elif kind == "while":
                while True:
                    c = self.eval(s[1], env)
                    if type(c) is not bool:
                        raise RillError(s[3], "condition must be bool, got " + type_name(c))
                    if not c:
                        break
                    self.block(s[2], Env(env))
            elif kind == "for":
                a = self.eval(s[2], env)
                b = self.eval(s[3], env)
                if type(a) is not int or type(b) is not int:
                    raise RillError(s[5], "for bounds must be int")
                for i in range(a, b):
                    inner = Env(env)
                    inner.vars[s[1]] = i
                    self.block(s[4], inner)
            else:   # return
                raise ReturnSignal(None if s[1] is None else self.eval(s[1], env))

    def check_index(self, target, idx, line):
        if type(idx) is not int:
            raise RillError(line, "index must be int, got " + type_name(idx))
        if not 0 <= idx < len(target):
            raise RillError(line, "index out of range")

    def eval(self, e, env):
        kind = e[0]
        if kind == "lit":
            return e[1]
        if kind == "name":
            name = e[1]
            while env is not None:
                if name in env.vars:
                    return env.vars[name]
                env = env.parent
            raise RillError(e[2], "undefined variable '%s'" % name)
        if kind == "bin":
            return self.binary(e[1], self.eval(e[2], env), self.eval(e[3], env), e[4])
        if kind == "call":
            callee = self.eval(e[1], env)
            args = [self.eval(a, env) for a in e[2]]
            return self.call(callee, args, e[3])
        if kind == "index":
            target = self.eval(e[1], env)
            idx = self.eval(e[2], env)
            if type(target) is not list and type(target) is not str:
                raise RillError(e[3], "cannot index " + type_name(target))
            self.check_index(target, idx, e[3])
            return target[idx]
        if kind == "logic":
            op = e[1]
            left = self.eval(e[2], env)
            if type(left) is not bool:
                raise RillError(e[4], "unsupported operand for %s: %s" % (op, type_name(left)))
            if left == (op == "or"):
                return left
            right = self.eval(e[3], env)
            if type(right) is not bool:
                raise RillError(e[4], "unsupported operand for %s: %s" % (op, type_name(right)))
            return right
        if kind == "not":
            v = self.eval(e[1], env)
            if type(v) is not bool:
                raise RillError(e[2], "unsupported operand for not: " + type_name(v))
            return not v
        if kind == "neg":
            v = self.eval(e[1], env)
            if type(v) is not int:
                raise RillError(e[2], "unsupported operand for -: " + type_name(v))
            return -v
        if kind == "list":
            return [self.eval(x, env) for x in e[1]]
        return Function(e[1], e[2], e[3], env)   # fn

    def binary(self, op, a, b, line):
        if op == "==":
            return equal(a, b)
        if op == "!=":
            return not equal(a, b)
        ta, tb = type(a), type(b)
        if ta is int and tb is int:
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            if op == "<":
                return a < b
            if op == "<=":
                return a <= b
            if op == ">":
                return a > b
            if op == ">=":
                return a >= b
            if b == 0:
                raise RillError(line, "division by zero")
            q = abs(a) // abs(b)
            if (a < 0) != (b < 0):
                q = -q
            return q if op == "/" else a - q * b
        if ta is tb and (ta is str or (ta is list and op == "+")):
            if op == "+":
                return a + b
            if op == "<":
                return a < b
            if op == "<=":
                return a <= b
            if op == ">":
                return a > b
            if op == ">=":
                return a >= b
        raise RillError(line, "unsupported operands for %s: %s and %s" % (op, type_name(a), type_name(b)))

    def call(self, f, args, line):
        if type(f) is Function:
            if len(args) != len(f.params):
                raise RillError(line, "%s expects %d arguments, got %d" % (f.name or "<fn>", len(f.params), len(args)))
            if self.depth >= MAX_DEPTH:
                raise RillError(line, "stack overflow")
            env = Env(f.env)
            env.vars.update(zip(f.params, args))
            self.depth += 1
            try:
                self.block(f.body, env)
            except ReturnSignal as r:
                return r.value
            finally:
                self.depth -= 1
            return None
        if type(f) is not Builtin:
            raise RillError(line, "not callable: " + type_name(f))
        if f.arity is not None and len(args) != f.arity:
            raise RillError(line, "%s expects %d arguments, got %d" % (f.name, f.arity, len(args)))
        name = f.name
        if name == "print":
            self.out.append(" ".join(display(a) for a in args) + "\n")
            return None
        v = args[0]
        if name == "str":
            return display(v)
        if name == "len":
            if type(v) is not str and type(v) is not list:
                raise RillError(line, "len expects string or list, got " + type_name(v))
            return len(v)
        if name == "push":
            if type(v) is not list:
                raise RillError(line, "push expects list, got " + type_name(v))
            v.append(args[1])
            return None
        if type(v) is int:
            return v
        if type(v) is not str:
            raise RillError(line, "int expects string or int, got " + type_name(v))
        digits = v[1:] if v.startswith("-") else v
        if not digits or any(not "0" <= ch <= "9" for ch in digits):
            raise RillError(line, "cannot convert to int: " + v)
        return int(v)


def _run(source, result):
    try:
        stmts = Parser(tokenize(source)).program()
    except RillError as e:
        result.append("error: line %d: syntax error\n" % e.line)
        return
    it = Interp()
    try:
        it.run(stmts)
    except RillError as e:
        it.out.append("error: line %d: %s\n" % (e.line, e.message))
    result.append("".join(it.out))


def run(source):
    """Run a Rill program and return its output (errors become the last line)."""
    result = []
    old_limit = sys.getrecursionlimit()
    old_stack = threading.stack_size()
    sys.setrecursionlimit(1000000)
    threading.stack_size(512 * 1024 * 1024)   # deep Rill recursion is deep Python recursion
    try:
        t = threading.Thread(target=_run, args=(source, result))
        t.start()
        t.join()
    finally:
        threading.stack_size(old_stack)
        sys.setrecursionlimit(old_limit)
    return result[0]
''',
    },
    # ==================== refactor_split ====================
    'refactor_split': {
        'inventory.py': r'''"""Legacy function API of the shop back office, kept for old callers: a thin facade over one default
stockroom.Warehouse. New code should use the stockroom package directly (see REFACTOR.md)."""
from stockroom import (CategoryMismatch, DuplicateLine, EmptyOrder, InsufficientStock, InvalidCost,
                       InvalidQuantity, InvalidSku, InvalidTier, StockroomError, UnknownCategory, UnknownSku,
                       Warehouse, run_command, stock_report)
from stockroom import low_stock as _low_stock

ADD_CODES = ((InvalidSku, -1), (InvalidQuantity, -2), (InvalidCost, -3), (UnknownCategory, -4), (CategoryMismatch, -5))
SHIP_CODES = ((UnknownSku, "ERR:unknown"), (InvalidQuantity, "ERR:qty"), (InsufficientStock, "ERR:short"))
ORDER_CODES = ((UnknownSku, "unknown"), (InvalidQuantity, "qty"), (InsufficientStock, "short"), (DuplicateLine, "dup"))
CONFIG_KEYS = (("low", "low_stock_default"), ("markup_pct", "markup_pct"), ("ship_flat", "shipping_flat"),
               ("ship_free_over", "free_shipping_over"))

_wh = Warehouse()


def reset():
    global _wh
    _wh = Warehouse()


def _coded(codes, default, fn, *args):
    """Call fn(*args); a StockroomError becomes its legacy code (default when the code table has none)."""
    try:
        return fn(*args)
    except StockroomError as e:
        return dict(codes).get(type(e), default)


def _order(fn, *args):
    try:
        return fn(*args)
    except EmptyOrder:
        return "ERR:empty"
    except InvalidTier:
        return "ERR:tier"
    except StockroomError as e:
        return "ERR:%s:%s" % (dict(ORDER_CODES)[type(e)], e.sku)


def _config_target(key):
    attr = dict(CONFIG_KEYS).get(key)
    return (_wh if key == "low" else _wh.policy), attr


def set_config(key, value):
    target, attr = _config_target(key)
    if attr is None or type(value) is not int or value < 0:
        return False
    setattr(target, attr, value)
    return True


def get_config(key):
    target, attr = _config_target(key)
    return None if attr is None else getattr(target, attr)


def set_tax(cat, bp):
    return _coded((), False, _wh.policy.set_tax, cat, bp) is None


def set_tiers(tiers):
    return _coded((), False, _wh.policy.set_bulk_tiers, tiers) is None


def add_item(sku, name, qty, unit_cost, cat="general"):
    r = _coded(ADD_CODES, None, _wh.receive, sku, name, qty, unit_cost, cat)
    return 0 if r is None else r


def remove_item(sku, qty):
    return _coded(SHIP_CODES, None, _wh.ship, sku, qty)


def on_hand(sku):
    return _coded((), -1, _wh.on_hand, sku)


def available(sku):
    return _coded((), -1, _wh.available, sku)


def reserve(sku, qty):
    return _coded((), False, _wh.reserve, sku, qty) is None


def release(sku, qty):
    return _coded((), False, _wh.release, sku, qty) is None


def set_min(sku, n):
    return _coded((), False, _wh.set_min, sku, n) is None


def set_price(sku, cents):
    return _coded((), False, _wh.set_price, sku, cents) is None


def get_price(sku):
    return _coded((), -1, _wh.price_of, sku)


def adjust(sku, new_qty, reason="count"):
    return _coded(((InsufficientStock, "ERR:reserved"),), None, _wh.adjust, sku, new_qty, reason)


def stock_value(cat=None):
    return _wh.value(cat)


def history(sku=None):
    return [tuple(m) for m in _wh.history(sku)]


def low_stock():
    return _low_stock(_wh)


def report():
    return stock_report(_wh)


def price_order(lines, tier="std", extras=None):
    return _order(_wh.quote, lines, tier, extras)


def place_order(lines, tier="std"):
    return _order(_wh.place_order, lines, tier)


def do(cmd):
    return run_command(_wh, cmd)

''',
        'stockroom/__init__.py': r'''"""stockroom: warehouse stock and order pricing."""
from .commands import run_command
from .errors import (CategoryMismatch, DuplicateLine, EmptyOrder, InsufficientStock, InvalidConfig, InvalidCost,
                     InvalidQuantity, InvalidSku, InvalidTier, StockroomError, UnknownCategory, UnknownSku)
from .pricing import PricingPolicy
from .reports import low_stock, stock_report
from .warehouse import Movement, Warehouse

__all__ = ["CategoryMismatch", "DuplicateLine", "EmptyOrder", "InsufficientStock", "InvalidConfig", "InvalidCost",
           "InvalidQuantity", "InvalidSku", "InvalidTier", "Movement", "PricingPolicy", "StockroomError",
           "UnknownCategory", "UnknownSku", "Warehouse", "low_stock", "run_command", "stock_report"]
''',
        'stockroom/commands.py': r'''"""Text commands of the handheld scanners."""
from .errors import (CategoryMismatch, InvalidCost, InvalidQuantity, InvalidSku, StockroomError, UnknownCategory,
                     UnknownSku)
from .reports import low_stock

ADD_CODES = ((InvalidSku, -1), (InvalidQuantity, -2), (InvalidCost, -3), (UnknownCategory, -4), (CategoryMismatch, -5))
SHIP_CODES = ((UnknownSku, "ERR:unknown"), (InvalidQuantity, "ERR:qty"))


def run_command(warehouse, text):
    p = text.split()
    if not p:
        return "ERR empty"
    verb, args = p[0].upper(), p[1:]
    arity = {"ADD": (4, 5), "REM": (2,), "RES": (2,), "REL": (2,), "QTY": (1,), "VAL": (0, 1), "LOW": (0,)}
    if verb not in arity:
        return "ERR verb"
    if len(args) not in arity[verb]:
        return "ERR args"
    try:
        if verb == "ADD":
            qty, cost = int(args[2]), int(args[3])
        elif verb in ("REM", "RES", "REL"):
            qty = int(args[1])
    except ValueError:
        return "ERR parse"
    if verb == "ADD":
        try:
            warehouse.receive(args[0], args[1], qty, cost, *args[4:])
        except StockroomError as e:
            return "ERR %d" % dict(ADD_CODES)[type(e)]
        return "OK"
    if verb == "REM":
        try:
            return "OK %d" % warehouse.ship(args[0], qty)
        except StockroomError as e:
            return dict(SHIP_CODES).get(type(e), "ERR:short")
    if verb in ("RES", "REL"):
        try:
            (warehouse.reserve if verb == "RES" else warehouse.release)(args[0], qty)
        except StockroomError:
            return "FAIL"
        return "OK"
    if verb == "QTY":
        try:
            return "%d %d" % (warehouse.on_hand(args[0]), warehouse.available(args[0]))
        except UnknownSku:
            return "ERR:unknown"
    if verb == "VAL":
        return "%d" % warehouse.value(*args)
    return ",".join(row[0] for row in low_stock(warehouse)) or "-"
''',
        'stockroom/errors.py': r'''"""Exceptions of the stockroom package (see REFACTOR.md for the legacy codes they replace)."""


class StockroomError(Exception):
    """Base class. `sku` names the item the error is about, when there is one."""

    def __init__(self, message="", sku=None):
        super().__init__(message)
        self.sku = sku


class InvalidSku(StockroomError, ValueError):
    pass


class InvalidQuantity(StockroomError, ValueError):
    pass


class InvalidCost(StockroomError, ValueError):
    pass


class UnknownCategory(StockroomError, KeyError):
    pass


class CategoryMismatch(StockroomError):
    pass


class UnknownSku(StockroomError, KeyError):
    pass


class InsufficientStock(StockroomError):
    pass


class InvalidTier(StockroomError, ValueError):
    pass


class EmptyOrder(StockroomError, ValueError):
    pass


class DuplicateLine(StockroomError):
    pass


class InvalidConfig(StockroomError, ValueError):
    pass
''',
        'stockroom/pricing.py': r'''"""Pricing rules: tax per category, bulk tiers, markup, shipping. All money is integer cents, rounded half up."""
from .errors import InvalidConfig, InvalidTier

DEFAULT_TAX_BP = (("general", 2000), ("food", 700), ("books", 0))
DEFAULT_BULK_TIERS = ((10, 5), (50, 10), (100, 15))
TIER_DISCOUNT_PCT = (("std", 0), ("gold", 3), ("staff", 20))
HANDLING_FEE = 250
HANDLING_OVER = 100


def _is_int(v):
    return type(v) is int


def percent(amount, pct):
    return (amount * pct + 50) // 100


class PricingPolicy:
    def __init__(self, tax_bp=None, bulk_tiers=None, markup_pct=40, shipping_flat=599, free_shipping_over=10000):
        self.tax_bp = {}
        for cat, bp in (dict(DEFAULT_TAX_BP) if tax_bp is None else dict(tax_bp)).items():
            self.set_tax(cat, bp)
        self.bulk_tiers = ()
        self.set_bulk_tiers(DEFAULT_BULK_TIERS if bulk_tiers is None else bulk_tiers)
        for v in (markup_pct, shipping_flat, free_shipping_over):
            if not _is_int(v) or v < 0:
                raise InvalidConfig("policy values must be non-negative integers")
        self.markup_pct = markup_pct
        self.shipping_flat = shipping_flat
        self.free_shipping_over = free_shipping_over

    def set_tax(self, category, bp):
        if type(category) is not str or category == "" or not _is_int(bp) or not 0 <= bp <= 10000:
            raise InvalidConfig("bad tax rate")
        self.tax_bp[category] = bp

    def set_bulk_tiers(self, tiers):
        new, last = [], 0
        try:
            for t in tiers:
                if len(t) != 2:
                    raise InvalidConfig("bad tier")
                m, p = t[0], t[1]
                if not _is_int(m) or not _is_int(p) or m < 1 or m <= last or not 0 <= p <= 100:
                    raise InvalidConfig("bad tier")
                last = m
                new.append((m, p))
        except TypeError:
            raise InvalidConfig("bad tiers") from None
        self.bulk_tiers = tuple(new)

    def bulk_discount_pct(self, qty):
        pct = 0
        for m, p in self.bulk_tiers:
            if qty >= m:
                pct = p
        return pct

    def default_price(self, unit_cost):
        return percent(unit_cost, 100 + self.markup_pct)

    def tax(self, category, amount):
        return (amount * self.tax_bp[category] + 5000) // 10000

    def tier_discount(self, tier, amount):
        pct = dict(TIER_DISCOUNT_PCT).get(tier)
        if pct is None:
            raise InvalidTier("unknown customer tier %r" % (tier,))
        return percent(amount, pct)

    def shipping(self, tier, amount):
        if tier == "staff" or amount >= self.free_shipping_over:
            return 0
        return self.shipping_flat
''',
        'stockroom/reports.py': r'''"""Read-only reports over a Warehouse."""


def _money(cents):
    return "%d.%02d" % (cents // 100, cents % 100)


def low_stock(warehouse):
    out = []
    for sku in warehouse.skus():
        _, _, on_hand, reserved, _, threshold = warehouse.describe(sku)
        if on_hand - reserved <= threshold:
            out.append((sku, on_hand - reserved, threshold))
    return out


def stock_report(warehouse):
    row = "%-10s %-20s %7s %8s %11s"
    lines = [row % ("SKU", "NAME", "ON HAND", "RESERVED", "VALUE")]
    grand = 0
    for sku in warehouse.skus():
        name, _, on_hand, reserved, value, _ = warehouse.describe(sku)
        grand += value
        lines.append(row % (sku, str(name)[:20], on_hand, reserved, _money(value)))
    lines.append(row % ("TOTAL", "", "", "", _money(grand)))
    return "\n".join(lines) + "\n"
''',
        'stockroom/warehouse.py': r'''"""One warehouse: stock in FIFO cost lots, reservations, movement log, order pricing."""
from collections import namedtuple

from .errors import (CategoryMismatch, DuplicateLine, EmptyOrder, InsufficientStock, InvalidCost, InvalidQuantity,
                     InvalidSku, InvalidTier, UnknownCategory, UnknownSku)
from .pricing import HANDLING_FEE, HANDLING_OVER, TIER_DISCOUNT_PCT, PricingPolicy, percent

Movement = namedtuple("Movement", "seq kind sku qty note")


def _is_int(v):
    return type(v) is int


class _Item:
    def __init__(self, name, category, unit_cost):
        self.name = name
        self.category = category
        self.lots = []
        self.reserved = 0
        self.min = None
        self.price = None
        self.last_cost = unit_cost

    def on_hand(self):
        return sum(q for q, _ in self.lots)

    def take(self, qty):
        """Remove qty oldest lot first; return the cost of what was removed."""
        cost = 0
        while qty > 0:
            lot = self.lots[0]
            n = min(lot[0], qty)
            cost += n * lot[1]
            qty -= n
            lot[0] -= n
            if lot[0] == 0:
                self.lots.pop(0)
        return cost


class Warehouse:
    def __init__(self, policy=None, low_stock_default=5):
        self.policy = PricingPolicy() if policy is None else policy
        self.low_stock_default = low_stock_default
        self._items = {}
        self._log = []

    # ---- internals
    def _item(self, sku):
        try:
            return self._items[sku]
        except KeyError:
            raise UnknownSku("unknown sku %r" % (sku,), sku) from None

    def _record(self, kind, sku, qty, note):
        self._log.append(Movement(len(self._log) + 1, kind, sku, qty, note))

    @staticmethod
    def _positive(qty, sku):
        if not _is_int(qty) or qty <= 0:
            raise InvalidQuantity("bad quantity %r" % (qty,), sku)

    # ---- stock
    def receive(self, sku, name, qty, unit_cost, category="general"):
        if type(sku) is not str or sku == "" or len(sku) > 10 or " " in sku or "\t" in sku:
            raise InvalidSku("bad sku %r" % (sku,), sku if type(sku) is str else None)
        self._positive(qty, sku)
        if not _is_int(unit_cost) or unit_cost < 0:
            raise InvalidCost("bad unit cost %r" % (unit_cost,), sku)
        if category not in self.policy.tax_bp:
            raise UnknownCategory("unknown category %r" % (category,), sku)
        item = self._items.get(sku)
        if item is None:
            item = self._items[sku] = _Item(name, category, unit_cost)
        elif item.category != category:
            raise CategoryMismatch("%s is in category %s" % (sku, item.category), sku)
        item.lots.append([qty, unit_cost])
        item.last_cost = unit_cost
        self._record("IN", sku, qty, "lot@%d" % unit_cost)

    def ship(self, sku, qty):
        item = self._item(sku)
        self._positive(qty, sku)
        if item.on_hand() - item.reserved < qty:
            raise InsufficientStock("not enough %s" % sku, sku)
        cost = item.take(qty)
        self._record("OUT", sku, qty, "ship")
        return cost

    def on_hand(self, sku):
        return self._item(sku).on_hand()

    def available(self, sku):
        item = self._item(sku)
        return item.on_hand() - item.reserved

    def reserve(self, sku, qty):
        item = self._item(sku)
        self._positive(qty, sku)
        if item.on_hand() - item.reserved < qty:
            raise InsufficientStock("not enough %s" % sku, sku)
        item.reserved += qty
        self._record("RES", sku, qty, "")

    def release(self, sku, qty):
        item = self._item(sku)
        self._positive(qty, sku)
        if qty > item.reserved:
            raise InsufficientStock("only %d of %s reserved" % (item.reserved, sku), sku)
        item.reserved -= qty
        self._record("REL", sku, qty, "")

    def set_min(self, sku, n):
        item = self._item(sku)
        if not _is_int(n) or n < 0:
            raise InvalidQuantity("bad threshold %r" % (n,), sku)
        item.min = n

    def set_price(self, sku, cents):
        item = self._item(sku)
        if not _is_int(cents) or cents < 0:
            raise InvalidCost("bad price %r" % (cents,), sku)
        item.price = cents

    def price_of(self, sku):
        item = self._item(sku)
        return item.price if item.price is not None else self.policy.default_price(item.last_cost)

    def adjust(self, sku, new_qty, reason="count"):
        item = self._item(sku)
        if not _is_int(new_qty) or new_qty < 0:
            raise InvalidQuantity("bad quantity %r" % (new_qty,), sku)
        if new_qty < item.reserved:
            raise InsufficientStock("%d of %s are reserved" % (item.reserved, sku), sku)
        delta = new_qty - item.on_hand()
        if delta == 0:
            return 0
        if delta > 0:
            item.lots.append([delta, item.last_cost])
        else:
            item.take(-delta)
        self._record("ADJ", sku, delta, reason)
        return delta

    def value(self, category=None):
        return sum(q * c for item in self._items.values() if category is None or item.category == category
                   for q, c in item.lots)

    def history(self, sku=None):
        return [m for m in self._log if sku is None or m.sku == sku]

    # ---- views for the reports
    def skus(self):
        return sorted(self._items)

    def describe(self, sku):
        """(name, category, on hand, reserved, value, threshold) of one item."""
        item = self._item(sku)
        return (item.name, item.category, item.on_hand(), item.reserved, sum(q * c for q, c in item.lots),
                item.min if item.min is not None else self.low_stock_default)

    # ---- orders
    def _price(self, lines, tier, extras, unique):
        if not lines:
            raise EmptyOrder("no order lines")
        if tier not in dict(TIER_DISCOUNT_PCT):
            raise InvalidTier("unknown customer tier %r" % (tier,))
        seen = set()
        for sku, qty in lines:
            if unique and sku in seen:
                raise DuplicateLine("%s appears twice" % sku, sku)
            seen.add(sku)
            item = self._item(sku)
            self._positive(qty, sku)
            if item.on_hand() - item.reserved < qty:
                raise InsufficientStock("not enough %s" % sku, sku)
        policy = self.policy
        out, subtotal, discount, net_total, tax_total, qty_total = [], 0, 0, 0, 0, 0
        for sku, qty in lines:
            item = self._items[sku]
            unit = self.price_of(sku)
            gross = unit * qty
            disc = percent(gross, policy.bulk_discount_pct(qty))
            net = gross - disc
            tax = policy.tax(item.category, net)
            out.append({"sku": sku, "qty": qty, "unit": unit, "gross": gross, "discount": disc, "net": net, "tax": tax})
            subtotal += gross
            discount += disc
            net_total += net
            tax_total += tax
            qty_total += qty
        tier_disc = policy.tier_discount(tier, net_total)
        shipping = policy.shipping(tier, net_total - tier_disc)
        extras = [tuple(e) for e in (extras or ())]
        if qty_total > HANDLING_OVER:
            extras.append(("handling", HANDLING_FEE))
        discount += tier_disc
        return {"lines": out, "subtotal": subtotal, "discount": discount, "tax": tax_total, "shipping": shipping,
                "extras": extras, "total": subtotal - discount + tax_total + shipping + sum(c for _, c in extras)}

    def quote(self, lines, tier="std", extras=None):
        return self._price(lines, tier, extras, unique=False)

    def place_order(self, lines, tier="std"):
        result = self._price(lines, tier, None, unique=True)
        cogs = 0
        for sku, qty in lines:
            cogs += self._items[sku].take(qty)
            self._record("OUT", sku, qty, "order")
        result["cogs"] = cogs
        result["margin"] = result["subtotal"] - result["discount"] - cogs
        return result
''',
    },
    # ==================== stale_report ====================
    'stale_report': {
        'reportgen/paginate.py': r'''"""Splitting the groups of a report into pages."""
from dataclasses import dataclass

from .errors import PageError


@dataclass(frozen=True)
class Page:
    items: list
    number: int       # 1-based
    page_count: int
    first: int        # 1-based position of the first item of this page (0 when the report is empty)
    last: int         # 1-based position of the last item of this page (0 when the report is empty)
    total: int        # items in the whole report


def count_pages(total, page_size):
    """Pages needed for total items; an empty report still has one page."""
    return max(1, -(-total // page_size))


def paginate(items, number, page_size):
    """The page with the given 1-based number."""
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise PageError("page size must be at least 1")
    total = len(items)
    pages = count_pages(total, page_size)
    if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= pages:
        raise PageError(f"page {number} out of range (1..{pages})")
    start = (number - 1) * page_size
    chunk = list(items[start:start + page_size])
    if not chunk:
        return Page(chunk, number, pages, 0, 0, total)
    return Page(chunk, number, pages, start + 1, start + len(chunk), total)


def footer(page):
    """'Page 2 of 3 | groups 11-20 of 25', or 'Page 1 of 1 | no groups' for an empty report."""
    if page.total == 0:
        return f"Page {page.number} of {page.page_count} | no groups"
    return f"Page {page.number} of {page.page_count} | groups {page.first}-{page.last} of {page.total}"
''',
        'reportgen/report.py': r'''"""build_report: fetch, group, sort, convert, paginate, render; rendered pages are cached."""
from dataclasses import astuple, dataclass

from .aggregate import convert, sort_groups, summarise
from .cache import ReportCache, make_key
from .config import default_config
from .errors import ReportError
from .formatter import decimals_for, render_page
from .paginate import footer, paginate


@dataclass(frozen=True)
class DataQuery:
    """What is read and how it is arranged."""
    source: str
    group_by: str
    sort: str
    descending: bool


@dataclass(frozen=True)
class ReportRequest:
    """A fully resolved request: no None left, currency code in upper case."""
    query: DataQuery
    currency: str
    page: int
    page_size: int


_default_cache = ReportCache()


def default_cache():
    """The cache used when build_report() is called without one."""
    return _default_cache


def resolve(source, group_by, currency, sort, descending, page, page_size, config):
    """Fill in the configured defaults and normalise, so equal requests compare equal."""
    if currency is None:
        currency = config["currency"]
    currency = str(currency).strip().upper()
    if currency not in config["rates"]:
        raise ReportError(f"no exchange rate for '{currency}'")
    if page_size is None:
        page_size = config["page_size"]
    query = DataQuery(str(source.name), group_by, sort, bool(descending))
    return ReportRequest(query, currency, page, page_size)


def cache_key(request):
    # everything that can change the text: the query, the currency, and the window that is shown
    return make_key("page", *astuple(request.query), request.currency, request.page, request.page_size)


def build_report(source, group_by="region", currency=None, sort="name", descending=False,
                 page=1, page_size=None, cache=None, config=None):
    """The requested page of the report as text. See README.md for the layout and the contracts."""
    if config is None:
        config = default_config()
    if cache is None:
        cache = _default_cache
    request = resolve(source, group_by, currency, sort, descending, page, page_size, config)
    key = cache_key(request)
    text = cache.get(key)
    if text is None:
        text = _render(source, request, config)
        cache.put(key, text)
    return text


def _render(source, request, config):
    query = request.query
    groups = sort_groups(summarise(source.fetch(), query.group_by), query.sort, query.descending)
    page = paginate(groups, request.page, request.page_size)
    rate = config["rates"][request.currency]
    decimals = decimals_for(request.currency)
    rows = [(g.name, g.orders, convert(g.total_cents, rate, decimals)) for g in page.items]
    grand = (sum(g.orders for g in groups),
             convert(sum(g.total_cents for g in groups), rate, decimals))
    return render_page(config["title"], query.group_by, request.currency, rows, grand, footer(page), config)
''',
    },
    # ==================== c_port ====================
    'c_port': {
        'codec.py': r'''"""Python port of codec.c (K5 block codec); same bytes as the C reference."""

MAX_IN = 4096
OUT_CAP = 8192
MIN_MATCH = 3
MAX_MATCH = 18
LAZY_BELOW = 8
RING_MAX = 255
MAGIC = 0xC5


def checksum16(data: bytes) -> int:
    a, b, w = 0x1D0F, 0, 0xFFF1
    for i, byte in enumerate(data):
        s = i & 7
        rot = ((byte << s) | (byte >> (8 - s))) & 0xFF
        a = (a * 251 + rot + w) & 0xFFFF
        b = (b + (a >> 3) + (a << 9)) & 0xFFFF
        b ^= b >> 11
        if a & 1:
            b = (b - (a >> 1)) & 0xFFFF
        w = (w + 0x3D) & 0xFFFF
    return (a ^ (b * 3)) & 0xFFFF


def _predict(p1: int, p2: int) -> int:
    slope = p1 - p2
    # C division and remainder truncate toward zero
    half = abs(slope) // 2
    rem = abs(slope) % 4
    if slope < 0:
        half, rem = -half, -rem
    return p1 + half + rem


def predict_encode(data: bytes) -> bytes:
    out = bytearray()
    p1 = p2 = 0
    for cur in data:
        r = (cur - _predict(p1, p2)) & 0xFF
        if r > 127:
            r -= 256
        out.append((-2 * r - 1 if r < 0 else 2 * r) & 0xFF)
        p2, p1 = p1, cur
    return bytes(out)


def predict_decode(data: bytes) -> bytes:
    out = bytearray()
    p1 = p2 = 0
    for z in data:
        r = -(z // 2) - 1 if z & 1 else z // 2
        cur = (_predict(p1, p2) + r) & 0xFF
        out.append(cur)
        p2, p1 = p1, cur
    return bytes(out)


def _find_match(data: bytes, pos: int):
    """Longest match for data[pos:] in the ring, which holds the last min(pos, 255) bytes before pos.

    Byte k of a match at distance d is data[pos - d + k] for every k: the ring for k < d, the lookahead itself
    after that (an overlapping copy)."""
    limit = min(len(data) - pos, MAX_MATCH)
    best = dist = 0
    for d in range(1, min(pos, RING_MAX) + 1):
        k = 0
        src = pos - d
        while k < limit and data[src + k] == data[pos + k]:
            k += 1
        if k > best:
            best, dist = k, d
    return best, dist


def lz_pack(data: bytes) -> bytes:
    if len(data) > MAX_IN:
        raise ValueError("block too long")
    n = len(data)
    out = bytearray()
    i = 0
    lit_start = lit_count = 0

    def flush():
        out.append(lit_count - 1)
        out.extend(data[lit_start:lit_start + lit_count])

    while i < n:
        length, dist = _find_match(data, i)
        if MIN_MATCH <= length < LAZY_BELOW and i + 1 < n:
            nxt, _ = _find_match(data, i + 1)
            if nxt > length + 1:
                length = 0
        if length < MIN_MATCH:
            if lit_count == 0:
                lit_start = i
            i += 1
            lit_count += 1
            if lit_count == 128:
                flush()
                lit_count = 0
            continue
        if lit_count:
            flush()
            lit_count = 0
        out.append(0x80 | (length - MIN_MATCH))
        out.append(dist)
        i += length
    if lit_count:
        flush()
    return bytes(out)


def _lz_unpack(data: bytes, cap: int) -> bytes:
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        t = data[i]
        i += 1
        if t < 0x80:
            run = t + 1
            if i + run > n or len(out) + run > cap:
                raise ValueError("bad literal run")
            out.extend(data[i:i + run])
            i += run
        else:
            length = (t & 0x0F) + MIN_MATCH
            if (t & 0x70) or i >= n:
                raise ValueError("bad match token")
            d = data[i]
            i += 1
            if d == 0 or d > min(len(out), RING_MAX) or len(out) + length > cap:
                raise ValueError("bad match")
            for _ in range(length):
                out.append(out[-d])
    return bytes(out)


def lz_unpack(data: bytes) -> bytes:
    return _lz_unpack(data, OUT_CAP)


def _check_word(block: bytes, payload_len: int, mode: int) -> int:
    return checksum16(block) ^ ((payload_len * 0x0101 + mode) & 0xFFFF)


def frame_pack(data: bytes) -> bytes:
    if len(data) > MAX_IN:
        raise ValueError("block too long")
    n = len(data)
    stage = predict_encode(data)
    packed = lz_pack(stage)
    mode = 1 if len(packed) < n else 0
    payload = packed if mode else stage
    ck = _check_word(data, len(payload), mode)
    return bytes([MAGIC, mode, n & 0xFF, n >> 8]) + payload + bytes([ck >> 8, ck & 0xFF])


def frame_unpack(data: bytes) -> bytes:
    n = len(data)
    if n < 6 or data[0] != MAGIC or data[1] > 1:
        raise ValueError("bad frame header")
    orig = data[2] | (data[3] << 8)
    payload = data[4:n - 2]
    if orig > MAX_IN:
        raise ValueError("block too long")
    if data[1] == 0:
        if len(payload) != orig:
            raise ValueError("length mismatch")
        stage = payload
    else:
        stage = _lz_unpack(payload, MAX_IN)
        if len(stage) != orig:
            raise ValueError("length mismatch")
    block = predict_decode(stage)
    ck = _check_word(block, len(payload), data[1])
    if data[n - 2] != ck >> 8 or data[n - 1] != ck & 0xFF:
        raise ValueError("check word mismatch")
    return block
''',
    },
    # ==================== worker_pool ====================
    'worker_pool': {
        'jobqueue.py': r'''"""A small thread pool: submit callables, collect their results, fold them into a running total.

README.md is the contract.
"""
import queue
import threading


class PoolClosed(RuntimeError):
    """submit() was called on a pool that is shutting down or shut down."""


class Job:
    """One submitted call. Created by WorkerPool.submit()."""

    def __init__(self, job_id, fn, args):
        self.id = job_id
        self.fn = fn
        self.args = args
        self._finished = threading.Event()
        self._value = None
        self._error = None

    def done(self):
        """True once the job has finished, successfully or not."""
        return self._finished.is_set()

    def result(self, timeout=None):
        """The value the job returned; re-raises the exception of a failed job.

        Waits for the job if needed; raises TimeoutError when it has not finished after
        timeout seconds (None: wait as long as it takes).
        """
        if not self._finished.wait(timeout):
            raise TimeoutError(f"job {self.id} did not finish in {timeout} s")
        if self._error is not None:
            raise self._error
        return self._value

    def _finish(self, value, error):
        self._value = value
        self._error = error
        self._finished.set()


class WorkerPool:
    """num_workers threads that run submitted jobs.

    reducer, when given, folds the value of every successful job into a running total:
    total = reducer(total, value), starting from initial.
    """

    def __init__(self, num_workers=4, reducer=None, initial=None):
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1")
        self._reducer = reducer
        self._total = initial
        self._queue = queue.Queue()
        self._lock = threading.Lock()        # jobs, counters, closed; also orders submit against shutdown
        self._fold_lock = threading.Lock()   # one reducer call at a time
        self._jobs = []
        self._completed = 0
        self._failed = 0
        self._closed = False
        self._threads = []
        for n in range(num_workers):
            thread = threading.Thread(target=self._work, name=f"jobqueue-{n}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def submit(self, fn, *args):
        """Queue fn(*args); returns its Job."""
        with self._lock:
            if self._closed:
                raise PoolClosed("the pool is shut down")
            job = Job(len(self._jobs), fn, args)
            self._jobs.append(job)
            self._queue.put(job)   # under the lock: always ahead of the stop markers of shutdown()
        return job

    def _work(self):
        while True:
            job = self._queue.get()
            if job is None:
                return
            self._run(job)

    def _run(self, job):
        try:
            value = job.fn(*job.args)
        except BaseException as exc:
            with self._lock:
                self._failed += 1
            job._finish(None, exc)
            return
        if self._reducer is not None:
            with self._fold_lock:
                self._total = self._reducer(self._total, value)
        with self._lock:
            self._completed += 1
        job._finish(value, None)

    def total(self):
        """The running total folded so far."""
        with self._fold_lock:
            return self._total

    def results(self):
        """One entry per submitted job, in submission order; waits for unfinished jobs.

        The entry of a failed job is its exception object.
        """
        with self._lock:
            jobs = list(self._jobs)
        collected = []
        for job in jobs:
            try:
                collected.append(job.result())
            except BaseException as exc:
                collected.append(exc)
        return collected

    def stats(self):
        """Counters: submitted, completed, failed, pending."""
        with self._lock:
            submitted = len(self._jobs)
            return {
                "submitted": submitted,
                "completed": self._completed,
                "failed": self._failed,
                "pending": submitted - self._completed - self._failed,
            }

    def shutdown(self, wait=True):
        """Stop accepting jobs; with wait=True return once every accepted job has run."""
        with self._lock:
            if not self._closed:
                self._closed = True
                for _ in self._threads:
                    self._queue.put(None)   # one stop marker per worker, behind every accepted job
        if wait:
            for thread in self._threads:
                thread.join()
''',
    },
    # ==================== db_migrate ====================
    'db_migrate': {
        'migrate.py': r'''#!/usr/bin/env python3
"""Migrate a shop database from schema v1 to v2 in place (see MIGRATION.md)."""
import datetime
import os
import re
import sqlite3
import sys

SCHEMA_V2 = """
CREATE TABLE customers (
    id         INTEGER PRIMARY KEY,
    first_name TEXT NOT NULL,
    last_name  TEXT NOT NULL,
    email      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    created_at TEXT NOT NULL
);
CREATE TABLE tags (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE customer_tags (
    customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    tag_id      INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    PRIMARY KEY (customer_id, tag_id)
);
CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
    total_cents INTEGER NOT NULL CHECK (total_cents >= 0),
    status      TEXT NOT NULL CHECK (status IN ('new', 'paid', 'shipped', 'cancelled'))
);
CREATE TABLE rejected_orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER,
    total       TEXT,
    status      TEXT,
    reason      TEXT NOT NULL CHECK (reason IN ('no_customer', 'bad_total'))
);
CREATE INDEX idx_orders_customer ON orders(customer_id);
"""

WS = " \t\n"
STATUS = {"new": "new", "open": "new", "pending": "new", "paid": "paid", "shipped": "shipped",
          "complete": "shipped", "completed": "shipped", "cancelled": "cancelled", "canceled": "cancelled",
          "void": "cancelled"}


def squeeze(text):
    return " ".join(text.split())


def split_name(full):
    full = full or ""
    if "," in full:
        last, first = full.split(",", 1)
        return squeeze(first), squeeze(last)
    words = full.split()
    if len(words) < 2:
        return "".join(words), ""
    return " ".join(words[:-1]), words[-1]


def parse_date(text):
    text = (text or "").strip(WS)
    m = re.fullmatch(r"([0-9]{4})-([0-9]{2})-([0-9]{2})", text)
    if m:
        y, mo, d = (int(g) for g in m.groups())
    else:
        m = re.fullmatch(r"([0-9]{1,2})/([0-9]{1,2})/([0-9]{4})", text)
        if not m:
            return None
        d, mo, y = (int(g) for g in m.groups())
    try:
        return datetime.date(y, mo, d).isoformat()
    except ValueError:
        return None


def parse_tags(text):
    return {t.strip(WS).lower() for t in (text or "").split(",")} - {""}


def parse_cents(text):
    if text is None:
        return None
    m = re.fullmatch(r"([0-9]+)(?:[.,]([0-9]{1,2}))?", str(text).strip(WS))
    if not m:
        return None
    return int(m.group(1)) * 100 + int((m.group(2) or "").ljust(2, "0"))


def convert(con):
    customers = con.execute("SELECT id, full_name, email, tags, created FROM customers ORDER BY id").fetchall()
    orders = con.execute("SELECT id, customer_id, total, status FROM orders ORDER BY id").fetchall()
    by_email, became = {}, {}
    for cid, full, email, tags, created in customers:
        email = (email or "").strip(WS).lower() or f"customer-{cid}@invalid.example"
        first, last = split_name(full)
        date = parse_date(created)
        if email not in by_email:       # rows come in id order: the first one is the lowest id
            by_email[email] = {"id": cid, "first": first, "last": last, "dates": [], "tags": set()}
        row = by_email[email]
        became[cid] = row["id"]
        row["tags"] |= parse_tags(tags)
        if date:
            row["dates"].append(date)
    for name in ("orders", "customers"):
        con.execute(f"DROP TABLE {name}")
    for stmt in SCHEMA_V2.split(";"):
        if stmt.strip():
            con.execute(stmt)
    tag_ids = {}
    for email, row in by_email.items():
        con.execute("INSERT INTO customers VALUES (?, ?, ?, ?, ?)",
                    (row["id"], row["first"], row["last"], email, min(row["dates"], default="1970-01-01")))
        for tag in sorted(row["tags"]):
            if tag not in tag_ids:
                tag_ids[tag] = con.execute("INSERT INTO tags (name) VALUES (?)", (tag,)).lastrowid
            con.execute("INSERT INTO customer_tags VALUES (?, ?)", (row["id"], tag_ids[tag]))
    for oid, cid, total, status in orders:
        cents = parse_cents(total)
        if cid not in became:
            con.execute("INSERT INTO rejected_orders VALUES (?, ?, ?, ?, 'no_customer')", (oid, cid, total, status))
        elif cents is None:
            con.execute("INSERT INTO rejected_orders VALUES (?, ?, ?, ?, 'bad_total')", (oid, cid, total, status))
        else:
            new_status = "new" if status is None else STATUS.get(str(status).strip(WS).lower(), "new")
            con.execute("INSERT INTO orders VALUES (?, ?, ?, ?)", (oid, became[cid], cents, new_status))
    con.execute("PRAGMA user_version = 2")


def main(argv):
    if len(argv) != 2:
        print("usage: migrate.py PATH", file=sys.stderr)
        return 3
    path = argv[1]
    if not os.path.isfile(path):
        print(f"error: {path} does not exist", file=sys.stderr)
        return 3
    con = sqlite3.connect(path, isolation_level=None)   # explicit transactions
    try:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version == 2:
            return 0
        if version != 1:
            print(f"error: {path} has schema version {version}, expected 1", file=sys.stderr)
            return 3
        con.execute("BEGIN IMMEDIATE")
        try:
            convert(con)
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
''',
    },
    # ==================== cli_report ====================
    'cli_report': {
        'tracker/cli.py': r'''"""The command line: one cmd_<name>(args, cfg) function per subcommand, registered in build_parser."""
import argparse
import datetime
import os
import sys

from . import __version__, config
from .errors import EXIT_OK, NotFoundError, TTError, UsageError
from .formatting import format_date, format_duration, render_table
from .models import Entry, normalize_tags, parse_date, parse_minutes
from .report import report
from .storage import load_entries, save_entries


class Parser(argparse.ArgumentParser):
    """argparse, but a bad command line goes through our own error path (exit code 2)."""

    def error(self, message):
        raise UsageError(message)


def today() -> str:
    """Today's date; TT_TODAY overrides the clock (used by the tests)."""
    return os.environ.get("TT_TODAY") or datetime.date.today().isoformat()


def cmd_add(args, cfg) -> int:
    project = args.project
    if project == "-":
        project = cfg["default_project"]
        if not project:
            raise UsageError("no default_project configured")
    if not project.strip() or project != project.strip():
        raise UsageError("project must not be empty or start or end with blanks")
    minutes = parse_minutes(args.minutes)
    date = parse_date(args.date) if args.date else today()
    entries, next_id = load_entries()
    entries.append(Entry(next_id, date, project, minutes, normalize_tags(args.tag), args.note))
    save_entries(entries, next_id + 1)
    print(f"added #{next_id}")
    return EXIT_OK


def cmd_list(args, cfg) -> int:
    entries, _ = load_entries()
    if args.project:
        entries = [e for e in entries if e.project == args.project]
    entries.sort(key=lambda e: (e.date, e.id))
    limit = cfg["list.limit"] if args.limit is None else args.limit
    if limit < 0:
        raise UsageError("--limit must not be negative")
    if limit:
        entries = entries[-limit:]
    if not entries:
        print("no entries")
        return EXIT_OK
    notes = cfg["list.show_notes"]
    headers = ["ID", "DATE", "PROJECT", "TIME", "TAGS"] + (["NOTE"] if notes else [])
    rows = []
    for e in entries:
        row = [f"#{e.id}", format_date(e.date, cfg["date_format"]), e.project, format_duration(e.minutes),
               ",".join(e.tags)]
        rows.append(row + ([e.note] if notes else []))
    footer = None
    if args.total:
        footer = ["", "", "TOTAL", format_duration(sum(e.minutes for e in entries)), ""] + ([""] if notes else [])
    sys.stdout.write(render_table(headers, rows, align="rllrl" + ("l" if notes else ""), footer=footer))
    return EXIT_OK


def cmd_rm(args, cfg) -> int:
    entries, next_id = load_entries()
    keep = [e for e in entries if e.id != args.id]
    if len(keep) == len(entries):
        raise NotFoundError(f"no entry #{args.id}")
    save_entries(keep, next_id)
    print(f"removed #{args.id}")
    return EXIT_OK


def cmd_projects(args, cfg) -> int:
    entries, _ = load_entries()
    counts = {}
    for e in entries:
        counts[e.project] = counts.get(e.project, 0) + 1
    if not counts:
        print("no entries")
        return EXIT_OK
    rows = [[name, str(counts[name])] for name in sorted(counts)]
    sys.stdout.write(render_table(["PROJECT", "ENTRIES"], rows, align="lr"))
    return EXIT_OK


def _show(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def cmd_config(args, cfg) -> int:
    if args.key:
        if args.key not in cfg:
            raise NotFoundError(f"unknown config key '{args.key}'")
        print(_show(cfg[args.key]))
        return EXIT_OK
    for key in sorted(cfg):
        print(f"{key} = {_show(cfg[key])}")
    return EXIT_OK


def cmd_report(args, cfg) -> int:
    entries, _ = load_entries()
    sys.stdout.write(report(entries, args, cfg))
    return EXIT_OK


def build_parser() -> Parser:
    parser = Parser(prog="tt", description="A small time tracker.")
    parser.add_argument("--version", action="version", version=f"tt {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("add", help="record time spent on a project")
    p.add_argument("project", metavar="PROJECT", help='project name ("-": the configured default_project)')
    p.add_argument("minutes", metavar="MINUTES")
    p.add_argument("--date", metavar="YYYY-MM-DD", help="day of the work (default: today)")
    p.add_argument("--tag", action="append", default=[], metavar="TAG", help="may be given several times")
    p.add_argument("--note", default="", metavar="TEXT")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("list", help="show entries, oldest first")
    p.add_argument("--project", metavar="PROJECT")
    p.add_argument("--limit", type=int, metavar="N", help="only the last N entries (default: config list.limit)")
    p.add_argument("--total", action="store_true", help="add a row with the total time")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("rm", help="delete an entry")
    p.add_argument("id", type=int, metavar="ID")
    p.set_defaults(func=cmd_rm)

    p = sub.add_parser("projects", help="list the projects and how many entries each has")
    p.set_defaults(func=cmd_projects)

    p = sub.add_parser("config", help="show the effective configuration, or one key of it")
    p.add_argument("key", nargs="?", metavar="KEY")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("report", help="time per project, tag or day")
    p.add_argument("--project", metavar="PROJECT")
    p.add_argument("--tag", action="append", default=[], metavar="TAG", help="may be given several times: all must match")
    p.add_argument("--from", dest="date_from", metavar="YYYY-MM-DD")
    p.add_argument("--to", dest="date_to", metavar="YYYY-MM-DD")
    p.add_argument("--min-minutes", metavar="N")
    p.add_argument("--by", choices=("project", "tag", "day"), default="project")
    p.add_argument("--sort", choices=("name", "total", "count"), default="name")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--format", choices=("table", "csv"), help="default: config report.format")
    p.set_defaults(func=cmd_report)
    return parser


def main(argv=None) -> int:
    try:
        args = build_parser().parse_args(argv)
        if not args.command:
            raise UsageError("no command given (try --help)")
        cfg = config.load()
        return args.func(args, cfg)
    except TTError as e:
        print(f"error: {e}", file=sys.stderr)
        return e.exit_code
''',
        'tracker/config.py': r'''"""Configuration: $TT_HOME/config.json merged over the defaults.

The file may nest sections ({"list": {"limit": 20}}) or use dotted names ({"list.limit": 20});
in code a setting is always addressed by its dotted key ("list.limit").

Every setting has a default in DEFAULTS, which also fixes its type. A setting that only allows
certain values has an entry in CHOICES. Keys of the file that are not in DEFAULTS are ignored.
The whole configuration is validated when it is loaded, so every command reports a broken
config.json in the same way (ConfigError, exit code 5).
"""
import json
import os
from pathlib import Path

from .errors import ConfigError

DEFAULTS = {
    "date_format": "iso",        # how dates are shown: iso 2026-03-05, eu 05.03.2026, us 03/05/2026
    "default_project": "",       # project used by `tt add` when PROJECT is "-"
    "list.limit": 0,             # `tt list` shows only the last N entries (0: all)
    "list.show_notes": True,     # `tt list` has a NOTE column
    "report.format": "table",    # output of `tt report` when --format is not given
}

CHOICES = {
    "date_format": ("iso", "eu", "us"),
    "report.format": ("table", "csv"),
}

_TYPE_NAMES = {str: "a string", int: "an integer", bool: "true or false"}


def home() -> Path:
    """The data directory: $TT_HOME, or ~/.tt."""
    return Path(os.environ.get("TT_HOME") or Path.home() / ".tt")


def _flatten(data: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in data.items():
        name = prefix + str(key)
        if isinstance(value, dict):
            flat.update(_flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def validate(cfg: dict) -> None:
    for key, default in DEFAULTS.items():
        value = cfg[key]
        if type(value) is not type(default):
            raise ConfigError(f"config: {key} must be {_TYPE_NAMES[type(default)]}, got {value!r}")
        if key in CHOICES and value not in CHOICES[key]:
            raise ConfigError(f"config: invalid value {value!r} for {key} "
                              f"(expected one of: {', '.join(CHOICES[key])})")
        if type(value) is int and value < 0:
            raise ConfigError(f"config: {key} must not be negative, got {value!r}")


def load() -> dict:
    """The effective configuration as a flat dict of dotted keys."""
    cfg = dict(DEFAULTS)
    path = home() / "config.json"
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as e:
            raise ConfigError(f"config: cannot read config.json: {e}")
        if not isinstance(data, dict):
            raise ConfigError("config: config.json must hold an object")
        for key, value in _flatten(data).items():
            if key in DEFAULTS:
                cfg[key] = value
    validate(cfg)
    return cfg
''',
        'tracker/report.py': r'''"""`tt report`: time per project, tag or day (docs/REPORT.md)."""
import csv
import io

from .errors import UsageError
from .formatting import format_date, format_duration, render_table
from .models import normalize_tags, parse_date

UNTAGGED = "(untagged)"


def parse_min_minutes(text) -> int:
    if text is None:
        return 0
    if not text.isascii() or not text.isdigit():
        raise UsageError("--min-minutes must be a non-negative integer")
    return int(text)


def select(entries, project=None, tags=(), date_from=None, date_to=None, min_minutes=0) -> list:
    """The entries that pass every filter."""
    tags = set(normalize_tags(tags))
    return [e for e in entries
            if (project is None or e.project == project)
            and tags <= set(e.tags)
            and (date_from is None or e.date >= date_from)
            and (date_to is None or e.date <= date_to)
            and e.minutes >= min_minutes]


def group(entries, by) -> list:
    """[(name, entries, minutes)], unsorted. With by="tag" an entry counts once in each of its tags."""
    groups = {}
    for e in entries:
        if by == "project":
            names = [e.project]
        elif by == "day":
            names = [e.date]
        else:
            names = e.tags or [UNTAGGED]
        for name in names:
            count, minutes = groups.get(name, (0, 0))
            groups[name] = (count + 1, minutes + e.minutes)
    return [(name, count, minutes) for name, (count, minutes) in groups.items()]


def order(groups, sort, reverse) -> list:
    """Sort by the chosen key; --reverse flips that key only, ties always go by name ascending."""
    if sort == "name":
        return sorted(groups, key=lambda g: g[0], reverse=reverse)
    index = 2 if sort == "total" else 1
    sign = 1 if reverse else -1
    return sorted(groups, key=lambda g: (sign * g[index], g[0]))


def share(minutes, total) -> int:
    """Percent of the total, rounded half up."""
    return (200 * minutes + total) // (2 * total)


def render(groups, by, total_entries, total_minutes, fmt, date_format) -> str:
    if fmt == "csv":
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([by, "entries", "minutes", "share"])
        for name, count, minutes in groups:
            writer.writerow([name, count, minutes, share(minutes, total_minutes)])
        return out.getvalue()
    if not groups:
        return "no entries\n"
    rows = [[format_date(name, date_format) if by == "day" else name, str(count), format_duration(minutes),
             f"{share(minutes, total_minutes)}%"] for name, count, minutes in groups]
    footer = ["TOTAL", str(total_entries), format_duration(total_minutes), "100%"]
    return render_table([by.upper(), "ENTRIES", "TIME", "SHARE"], rows, align="lrrr", footer=footer)


def report(entries, args, cfg) -> str:
    date_from = parse_date(args.date_from) if args.date_from else None
    date_to = parse_date(args.date_to) if args.date_to else None
    if date_from and date_to and date_from > date_to:
        raise UsageError("--from must not be after --to")
    chosen = select(entries, args.project, args.tag, date_from, date_to, parse_min_minutes(args.min_minutes))
    groups = order(group(chosen, args.by), args.sort, args.reverse)
    return render(groups, args.by, len(chosen), sum(e.minutes for e in chosen),
                  args.format or cfg["report.format"], cfg["date_format"])
''',
    },
    # ==================== fast_timeline ====================
    'fast_timeline': {
        'timeline.py': r'''"""Timeline of weighted intervals: batch processing of add / remove / query operations.

See README.md for the exact meaning of every operation.

The batch is known in advance, so the coordinates are compressed to the distinct query points. `count` is a Fenwick
tree with range updates; `heaviest` is a segment tree over the query points whose nodes hold heaps of the intervals
that cover the node's whole range, with removed intervals dropped lazily when they reach the top of a heap.
"""
from bisect import bisect_left, bisect_right
from heapq import heappop, heappush


def run(ops):
    """Process the operations in order and return the answers of the queries, in order."""
    for op in ops:
        if op[0] not in ("add", "remove", "count", "heaviest"):
            raise ValueError(f"unknown operation {op[0]!r}")
    points = sorted({op[1] for op in ops if op[0] in ("count", "heaviest")})
    index = {t: i for i, t in enumerate(points)}
    m = len(points)
    size = 1
    while size < m:
        size *= 2
    fenwick = [0] * (m + 2)
    heaps = [None] * (2 * size)
    span = {}            # id of an active interval -> (first point index, one past the last)
    dead = set()         # ids removed while still inside some heap
    answers = []

    def fenwick_add(i, delta):
        i += 1
        while i <= m + 1:
            fenwick[i] += delta
            i += i & -i

    for op in ops:
        kind = op[0]
        if kind == "add":
            _, ident, lo, hi, weight = op
            left, right = bisect_left(points, lo), bisect_right(points, hi)
            if left >= right:
                continue                    # no query point inside: it can never show up in an answer
            span[ident] = (left, right)
            fenwick_add(left, 1)
            fenwick_add(right, -1)
            item = (-weight, ident)
            left += size
            right += size
            while left < right:
                if left & 1:
                    if heaps[left] is None:
                        heaps[left] = []
                    heappush(heaps[left], item)
                    left += 1
                if right & 1:
                    right -= 1
                    if heaps[right] is None:
                        heaps[right] = []
                    heappush(heaps[right], item)
                left >>= 1
                right >>= 1
        elif kind == "remove":
            found = span.pop(op[1], None)
            if found is not None:
                fenwick_add(found[0], -1)
                fenwick_add(found[1], 1)
                dead.add(op[1])
        elif kind == "count":
            i = index[op[1]] + 1
            total = 0
            while i > 0:
                total += fenwick[i]
                i -= i & -i
            answers.append(total)
        else:
            node = index[op[1]] + size
            best = None
            while node:
                heap = heaps[node]
                if heap:
                    while heap and heap[0][1] in dead:
                        heappop(heap)
                    if heap and (best is None or heap[0] < best):
                        best = heap[0]
                node >>= 1
            answers.append(None if best is None else best[1])
    return answers
''',
    },
    # ==================== config_parser ====================
    'config_parser': {
        'kcf.py': r'''"""KCF configuration parser. See FORMAT.md."""
import re

NAME_START = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_"
NAME_CHARS = NAME_START + "0123456789-"
HEX_DIGITS = "0123456789abcdefABCDEF"
WS = " \t"
INT_RE = re.compile(r"[+-]?(0|[1-9](_?[0-9])*)")
HEX_RE = re.compile(r"[+-]?0x[0-9A-Fa-f](_?[0-9A-Fa-f])*")
FLOAT_RE = re.compile(r"[+-]?(0|[1-9][0-9]*)(\.[0-9]+([eE][+-]?[0-9]+)?|[eE][+-]?[0-9]+)")
WORDS = {"true": True, "false": False, "null": None}
SIMPLE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}


class ParseError(Exception):
    def __init__(self, line, col, message):
        super().__init__("%d:%d: %s" % (line, col, message))
        self.line = line
        self.col = col
        self.message = message


class _Parser:
    def __init__(self, text):
        self.lines = [ln[:-1] if ln.endswith("\r") else ln for ln in text.split("\n")]
        self.ln = 0     # index of the current line
        self.col = 0    # index in the current line (only meaningful while reading a value)

    def error(self, ln, col, message):
        return ParseError(ln + 1, col + 1, message)

    def skip_ws(self, line, j):
        while j < len(line) and line[j] in WS:
            j += 1
        return j

    def document(self):
        root = {}
        table = root
        opened = set()
        while self.ln < len(self.lines):
            line = self.lines[self.ln]
            i = self.skip_ws(line, 0)
            if i == len(line) or line[i] == "#":
                self.ln += 1
            elif line[i] == "[":
                table = self.header(root, opened, line, i)
            elif line[i] in NAME_START:
                self.entry(table, line, i)
            else:
                raise self.error(self.ln, i, "invalid key")
        return root

    def end_of_line(self, j):
        """After a header or a value: only whitespace and a comment may follow; then go to the next line."""
        line = self.lines[self.ln]
        j = self.skip_ws(line, j)
        if j < len(line) and line[j] != "#":
            raise self.error(self.ln, j, "unexpected character")
        self.ln += 1

    def header(self, root, opened, line, i):
        ln = self.ln
        j = i + 1
        path = []
        while True:
            if j >= len(line) or line[j] not in NAME_START:
                raise self.error(ln, j, "invalid section name")
            k = j
            while k < len(line) and line[k] in NAME_CHARS:
                k += 1
            path.append(line[j:k])
            j = k
            if j < len(line) and line[j] == ".":
                j += 1
            elif j < len(line) and line[j] == "]":
                j += 1
                break
            else:
                raise self.error(ln, j, "invalid section name")
        self.end_of_line(j)
        if tuple(path) in opened:
            raise self.error(ln, i, "duplicate section")
        table = root
        for name in path:
            if name not in table:
                table[name] = {}
            elif not isinstance(table[name], dict):
                raise self.error(ln, i, "duplicate section")
            table = table[name]
        opened.add(tuple(path))
        return table

    def entry(self, table, line, i):
        ln = self.ln
        k = i
        while k < len(line) and line[k] in NAME_CHARS:
            k += 1
        key = line[i:k]
        j = self.skip_ws(line, k)
        if j >= len(line) or line[j] != "=":
            raise self.error(ln, j, "expected '='")
        j = self.skip_ws(line, j + 1)
        if j >= len(line) or line[j] == "#":
            raise self.error(ln, j, "missing value")
        self.col = j
        value = self.value()
        self.end_of_line(self.col)
        if key in table:
            raise self.error(ln, i, "duplicate key")
        table[key] = value

    def value(self):
        line = self.lines[self.ln]
        c = line[self.col]
        if line.startswith('"""', self.col):
            return self.multiline()
        if c == '"':
            return self.basic()
        if c == "'":
            end = line.find("'", self.col + 1)
            if end < 0:
                raise self.error(self.ln, self.col, "unterminated string")
            text = line[self.col + 1:end]
            self.col = end + 1
            return text
        if c == "[":
            return self.list()
        j = self.col
        while j < len(line) and line[j] not in " \t#,]":
            j += 1
        token = line[self.col:j]
        start = self.col
        self.col = j
        if token in WORDS:
            return WORDS[token]
        if INT_RE.fullmatch(token):
            return int(token.replace("_", ""))
        if HEX_RE.fullmatch(token):
            return int(token.replace("_", ""), 16)
        if FLOAT_RE.fullmatch(token):
            return float(token)
        raise self.error(self.ln, start, "invalid value")

    def escape(self, line, j):
        """line[j] is a backslash and not the last character handled by the caller -> (text, next index)"""
        nxt = line[j + 1] if j + 1 < len(line) else ""
        if nxt in SIMPLE_ESCAPES and nxt:
            return SIMPLE_ESCAPES[nxt], j + 2
        digits = line[j + 2:j + 6]
        if nxt == "u" and len(digits) == 4 and all(d in HEX_DIGITS for d in digits):
            return chr(int(digits, 16)), j + 6
        raise self.error(self.ln, j, "invalid escape")

    def basic(self):
        line = self.lines[self.ln]
        start = self.col
        j = start + 1
        out = []
        while True:
            if j >= len(line):
                raise self.error(self.ln, start, "unterminated string")
            ch = line[j]
            if ch == '"':
                self.col = j + 1
                return "".join(out)
            if ch == "\\":
                text, j = self.escape(line, j)
                out.append(text)
            else:
                out.append(ch)
                j += 1

    def multiline(self):
        start = (self.ln, self.col, "unterminated string")
        line = self.lines[self.ln]
        j = self.col + 3
        out = []
        first = True
        while True:
            if j >= len(line):
                if self.ln + 1 >= len(self.lines):
                    raise self.error(*start)
                if not first:
                    out.append("\n")
                self.ln += 1
                line = self.lines[self.ln]
                j = 0
            elif line.startswith('"""', j):
                self.col = j + 3
                return "".join(out)
            elif line[j] == "\\" and j + 1 == len(line):
                if self.ln + 1 >= len(self.lines):
                    raise self.error(*start)
                self.ln += 1
                line = self.lines[self.ln]
                j = self.skip_ws(line, 0)
            elif line[j] == "\\":
                text, j = self.escape(line, j)
                out.append(text)
            else:
                out.append(line[j])
                j += 1
            first = False

    def list_gap(self, start):
        """Skip whitespace, comments and line breaks inside a list; the text may not end here."""
        while True:
            line = self.lines[self.ln]
            self.col = self.skip_ws(line, self.col)
            if self.col < len(line) and line[self.col] != "#":
                return line[self.col]
            if self.ln + 1 >= len(self.lines):
                raise self.error(*start)
            self.ln += 1
            self.col = 0

    def list(self):
        start = (self.ln, self.col, "unterminated list")
        self.col += 1
        items = []
        while True:
            if self.list_gap(start) == "]":
                break
            items.append(self.value())
            c = self.list_gap(start)
            if c == ",":
                self.col += 1
            elif c != "]":
                raise self.error(self.ln, self.col, "expected ',' or ']'")
        self.col += 1
        return items


def parse(text):
    """Parse a KCF document into nested dicts; raise ParseError(line, col, message) for the first problem."""
    return _Parser(text).document()
''',
    },
    # ==================== house_rules ====================
    'house_rules': {
        'API.md': r'''# API

Every public name of `durations`, in the order of `__all__`.

## DurationError

`class DurationError(ValueError)`

The exception raised for text that is not a duration and for arguments that are out of range.

## add

`add(first: str, second: str) -> str`

The sum of two duration texts, as a duration text: `add("45m", "30m")` is `1h15m`.

## format_duration

`format_duration(seconds: int) -> str`

The compact text of a number of seconds. Units with a zero count are left out, zero seconds is
`0s`, and a negative value gets a leading `-`: `format_duration(-5400)` is `-1h30m`.

## humanize

`humanize(seconds: int, max_units: int = 2) -> str`

A number of seconds as text for people: `humanize(5400)` is `1 hour, 30 minutes`. At most
`max_units` units are shown, starting at the largest unit that fits, and the value is rounded,
halves up, to the smallest unit shown. Zero is `0 seconds`; a negative value starts with
`minus `.

## parse

`parse(text: str) -> int`

The number of seconds of a duration text. Units must go from larger to smaller and may not
repeat; a leading `+` or `-` is the sign of the whole duration; surrounding whitespace is
ignored.

## scale

`scale(text: str, factor: int) -> str`

A duration text multiplied by a whole factor: `scale("20m", 3)` is `1h`.
''',
        'CHANGELOG.md': r'''# Changelog

## [1.5.0] - 2026-12-18

### Added

- `humanize` writes a number of seconds as text for people (#482).

### Fixed

- `parse` applies a leading `-` to the whole duration, not only to its first component (#479).

## [1.4.2] - 2026-10-05

### Fixed

- `format_duration` writes `0s` for zero seconds instead of an empty text (#471).

## [1.4.1] - 2026-08-17

### Fixed

- `parse` rejects a unit that appears twice, as in `1h2h` (#463).
- `scale` rejects a factor that is not a whole number (#460).

## [1.4.0] - 2026-06-01

### Added

- `scale` multiplies a duration text by a whole factor (#455).

### Changed

- `parse` ignores whitespace around the text (#452).

## [1.3.0] - 2026-03-09

### Added

- `add` sums two duration texts (#431).
''',
        'README.md': r'''# durations

Compact duration texts such as `1h30m`, to seconds and back. Standard library only.

```python
from durations import add, format_duration, parse

parse("1h30m")            # 5400
format_duration(93784)    # '1d2h3m4s'
add("45m", "30m")         # '1h15m'
```

A duration text is an optional sign and one or more components, each a whole number and a
unit: `w` (week), `d` (day), `h` (hour), `m` (minute), `s` (second), from larger to smaller.

## Public names

| name | summary |
|------|---------|
| `DurationError` | The exception raised for every bad input. |
| `add` | Sum of two duration texts. |
| `format_duration` | Seconds to a duration text. |
| `humanize` | Seconds to text for people, such as `1 hour, 30 minutes`. |
| `parse` | A duration text to seconds. |
| `scale` | A duration text multiplied by a whole factor. |

Details are in [API.md](API.md), the history in [CHANGELOG.md](CHANGELOG.md), and the rules
for changes in [CONTRIBUTING.md](CONTRIBUTING.md).
''',
        'durations/__init__.py': r'''"""durations: compact duration texts such as ``1h30m``, to seconds and back."""
from .arith import add, scale
from .errors import DurationError
from .formatter import format_duration, humanize
from .parser import parse

__version__ = "1.5.0"

__all__ = ["DurationError", "add", "format_duration", "humanize", "parse", "scale"]
''',
        'durations/formatter.py': r'''"""Seconds to text."""
from .errors import DurationError
from .units import UNITS


def _check_seconds(seconds: object) -> None:
    if isinstance(seconds, bool) or not isinstance(seconds, int):
        raise DurationError("seconds must be an integer")


def format_duration(seconds: int) -> str:
    """Return the compact text of a number of seconds, the inverse of ``parse``.

    Units with a zero count are left out; zero seconds is ``0s``; a negative value gets a
    leading ``-``.
    """
    _check_seconds(seconds)
    if seconds == 0:
        return "0s"
    rest = abs(seconds)
    parts = []
    for symbol, _name, size in UNITS:
        count, rest = divmod(rest, size)
        if count:
            parts.append(f"{count}{symbol}")
    return ("-" if seconds < 0 else "") + "".join(parts)


def humanize(seconds: int, max_units: int = 2) -> str:
    """Return a number of seconds as text for people, such as ``1 hour, 30 minutes``.

    At most max_units units are shown, starting at the largest unit that fits; the value is
    rounded, halves up, to the smallest unit shown.
    """
    _check_seconds(seconds)
    if isinstance(max_units, bool) or not isinstance(max_units, int) or max_units < 1:
        raise DurationError("max_units must be at least 1")
    if seconds == 0:
        return "0 seconds"
    rest = abs(seconds)
    leading = next(rank for rank, (_symbol, _name, size) in enumerate(UNITS) if size <= rest)
    smallest = UNITS[min(leading + max_units, len(UNITS)) - 1][2]
    rest = (rest + smallest // 2) // smallest * smallest
    parts = []
    for _symbol, name, size in UNITS:
        count, rest = divmod(rest, size)
        if count:
            parts.append(f"{count} {name}" + ("" if count == 1 else "s"))
    return ("minus " if seconds < 0 else "") + ", ".join(parts)
''',
        'durations/parser.py': r'''"""Text to seconds."""
import re

from .errors import DurationError
from .units import RANK, SECONDS

_COMPONENT = re.compile(r"(\d+)([wdhms])")


def parse(text: str) -> int:
    """Return the number of seconds of a duration text such as ``1h30m``.

    A duration is an optional sign followed by one or more components, each a whole number
    and a unit (w, d, h, m, s). Units must go from larger to smaller and may not repeat.
    Surrounding whitespace is ignored.
    """
    if not isinstance(text, str):
        raise DurationError("a duration must be text")
    body = text.strip()
    negative = body.startswith("-")
    if body[:1] in ("+", "-"):
        body = body[1:]
    if not body:
        raise DurationError(f"not a duration: {text!r}")
    seconds = 0
    rank = -1
    position = 0
    while position < len(body):
        match = _COMPONENT.match(body, position)
        if match is None:
            raise DurationError(f"not a duration: {text!r}")
        count, symbol = int(match.group(1)), match.group(2)
        if RANK[symbol] <= rank:
            raise DurationError(f"units out of order in {text!r}")
        seconds += count * SECONDS[symbol]
        rank = RANK[symbol]
        position = match.end()
    return -seconds if negative else seconds
''',
        'pyproject.toml': r'''[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "durations"
version = "1.5.0"
description = "Compact duration texts such as 1h30m, to seconds and back."
readme = "README.md"
requires-python = ">=3.10"
license = { file = "LICENSE" }
dependencies = []

[tool.setuptools]
packages = ["durations"]
''',
        'tests/test_durations.py': r'''import unittest

from durations import DurationError, add, format_duration, humanize, parse, scale


class ParseTests(unittest.TestCase):
    def test_parse_single_unit(self):
        self.assertEqual(parse("45s"), 45)
        self.assertEqual(parse("2h"), 7200)
        self.assertEqual(parse("1w"), 604800)

    def test_parse_several_units(self):
        self.assertEqual(parse("1h30m"), 5400)
        self.assertEqual(parse("1d2h3m4s"), 93784)

    def test_parse_sign_on_single_unit(self):
        self.assertEqual(parse("-45s"), -45)
        self.assertEqual(parse("+2h"), 7200)

    def test_parse_sign_covers_every_component(self):
        self.assertEqual(parse("-1h30m"), -5400)
        self.assertEqual(parse("+1h30m"), 5400)
        self.assertEqual(add("-1h30m", "2h"), "30m")

    def test_parse_ignores_surrounding_whitespace(self):
        self.assertEqual(parse("  10m "), 600)

    def test_parse_rejects_wrong_order(self):
        with self.assertRaises(DurationError):
            parse("30m1h")

    def test_parse_rejects_repeated_unit(self):
        with self.assertRaises(DurationError):
            parse("1h2h")

    def test_parse_rejects_garbage(self):
        for text in ("", "h", "12", "1h 30m", "1.5h", "-"):
            with self.assertRaises(DurationError):
                parse(text)


class FormatTests(unittest.TestCase):
    def test_format_duration_leaves_out_zero_units(self):
        self.assertEqual(format_duration(3600), "1h")
        self.assertEqual(format_duration(93784), "1d2h3m4s")

    def test_format_duration_zero(self):
        self.assertEqual(format_duration(0), "0s")

    def test_format_duration_negative(self):
        self.assertEqual(format_duration(-5400), "-1h30m")

    def test_format_duration_rejects_non_integer(self):
        with self.assertRaises(DurationError):
            format_duration(1.5)


class HumanizeTests(unittest.TestCase):
    def test_humanize_two_units_by_default(self):
        self.assertEqual(humanize(5400), "1 hour, 30 minutes")
        self.assertEqual(humanize(3661), "1 hour, 1 minute")
        self.assertEqual(humanize(3661, 3), "1 hour, 1 minute, 1 second")

    def test_humanize_rounding_carries(self):
        self.assertEqual(humanize(3570, 1), "1 hour")
        self.assertEqual(humanize(90, 1), "2 minutes")
        self.assertEqual(humanize(86700), "1 day")

    def test_humanize_zero_and_negative(self):
        self.assertEqual(humanize(0), "0 seconds")
        self.assertEqual(humanize(-90), "minus 1 minute, 30 seconds")

    def test_humanize_rejects_bad_arguments(self):
        with self.assertRaises(DurationError):
            humanize(10, 0)
        with self.assertRaises(DurationError):
            humanize(1.5)


class ArithTests(unittest.TestCase):
    def test_add_carries_into_larger_unit(self):
        self.assertEqual(add("45m", "30m"), "1h15m")

    def test_scale_multiplies(self):
        self.assertEqual(scale("20m", 3), "1h")
        self.assertEqual(scale("1h", -2), "-2h")

    def test_scale_rejects_fraction(self):
        with self.assertRaises(DurationError):
            scale("1h", 0.5)


if __name__ == "__main__":
    unittest.main()
''',
    },
}
