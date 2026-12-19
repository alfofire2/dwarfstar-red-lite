#!/usr/bin/env python3
"""dev86: ten extra-hard, self-contained coding tasks for scripts/dev/agent_eval.py (`XHARD_TASKS`).

The basic / repo / hard suites are saturated by the local models, so they cannot tell two quantizations apart.
These tasks need several minutes of agentic work each and are graded by hidden tests with partial credit.

Task dict (the format of agent_eval.py, plus nested paths in `files`):
  id         short name
  prompt     what the agent is told
  files      {relative path: text} written into a fresh directory before the run (parent directories are created)
  unchanged  fixture paths the agent must not modify
  check      a Python script written to check_task.py in the work directory AFTER the agent finished and run
             there with python3 (timeout 120 s). It holds the hidden cases, exits non-zero unless all of them
             pass, and always prints `SCORE <passed>/<total>` as its last stdout line.

Every check is `_HARNESS` + the task's own body (joined at the bottom of this file). The harness runs the code
under test only in subprocesses with timeouts and stops starting new work after 70 s, so a hanging solution
fails cases instead of hanging the evaluation. A line `#EMBED NAME path` in a body becomes
`NAME = <text of that pristine fixture file>`: checks that need the original (the C reference, the legacy module,
the slow implementation) take it from here, not from the work directory the agent could have edited.

    python3 scripts/dev/agent_tasks_xhard.py --selftest [--tasks a,b]   # every pristine fixture fails its check,
                                                                        # fixture + reference solution passes it
    python3 scripts/dev/agent_tasks_xhard.py --extract ID DIR [--solved]  # write a task's files (and check) to DIR

The reference solutions are in agent_tasks_xhard_solutions.py (never copied into a work directory).
All texts are ASCII. The fixtures and checks need only python3 (3.12) and, for `c_port`, the system `cc`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

_HARNESS = r'''# ---- shared harness of the hidden checks (prepended to every check) ----
import json
import os
import subprocess
import sys
import time

_T0 = time.monotonic()
_BUDGET = 70.0   # the runner kills a check at 120 s: stop starting new work long before that
_RESULTS = []


def left(cap):
    """Seconds one step may still take: cap, bounded by what is left of the budget (never under 0.5)."""
    return max(0.5, min(cap, _BUDGET - (time.monotonic() - _T0)))


def case(name, fn, *args):
    """One hidden case. Any exception fails it; cases started after the budget fail without running."""
    if time.monotonic() - _T0 > _BUDGET:
        _RESULTS.append((name, "not run: the check's time budget was used up"))
        return False
    try:
        fn(*args)
    except BaseException as e:   # also SystemExit / KeyboardInterrupt raised by the code under test
        _RESULTS.append((name, f"{type(e).__name__}: {e}"))
        return False
    _RESULTS.append((name, None))
    return True


def sh(argv, timeout=10, cwd=None, env=None, stdin_text=None):
    """Run a command -> (returncode, stdout, stderr). A timeout is an AssertionError."""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=left(timeout), cwd=cwd, env=env,
                           input=stdin_text, stdin=None if stdin_text is not None else subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise AssertionError(f"timed out after {timeout} s")
    return r.returncode, r.stdout, r.stderr


def run_py(code, timeout=10, cwd=None, env=None, args=()):
    """python3 -c CODE (the code under test always runs in a subprocess) -> (returncode, stdout, stderr)."""
    return sh([sys.executable, "-c", code, *args], timeout=timeout, cwd=cwd, env=env)


def py_json(code, timeout=10, cwd=None, env=None, args=()):
    """Run CODE, which must exit 0 and print one JSON value as its last stdout line; return that value."""
    rc, out, err = run_py(code, timeout, cwd, env, args)
    assert rc == 0, "exit %d: %s" % (rc, (err.strip().splitlines() or ["no stderr"])[-1][:200])
    lines = out.strip().splitlines()
    assert lines, "no output"
    return json.loads(lines[-1])


def finish():
    failed = [(n, e) for n, e in _RESULTS if e]
    for n, e in failed[:15]:
        print(f"FAIL {n}: {e[:240]}")
    print(f"SCORE {len(_RESULTS) - len(failed)}/{len(_RESULTS)}")
    sys.stdout.flush()
    if failed:
        sys.stderr.write(f"{len(failed)} of {len(_RESULTS)} hidden cases failed; first: "
                         f"{failed[0][0]}: {failed[0][1][:120]}\n")
        sys.exit(1)
    sys.exit(0)


_ = os   # os is for the checks below
# ---- end of the shared harness ----
'''

XHARD_TASKS = [
    # ==================== interp ====================
    {
        "id": 'interp',
        "prompt": ('Implement the Rill language specified in spec.md: create interp.py with a function run(source) '
                   'that takes the program text and returns everything the program prints as one string, exactly as '
                   'the specification says, including the final error line (with the line number the spec defines) '
                   'for syntax errors and runtime errors. Use only the Python 3 standard library. test_examples.py '
                   'holds three examples (python3 -m unittest test_examples.py). The grading runs about 80 further '
                   'programs that cover every section of the spec: scopes and closures, integer division and '
                   'remainder, short-circuit logic, the display form of values, each error message with its line '
                   'number, syntax errors, loops of up to 100 000 iterations, and recursion right up to the '
                   'call-depth limit of section 5.5. Do not change spec.md or test_examples.py.'),
        "files": {
            'spec.md': r'''# Rill: language specification

`interp.py` provides `run(source: str) -> str`. It runs a Rill program and returns everything the
program printed, as one string. `run` never raises, whatever the program text is: an error in the
program becomes the last line of the returned string (section 8).

## 1. Tokens

- Whitespace (space, tab, carriage return, newline) separates tokens and is otherwise ignored.
  `#` starts a comment that runs to the end of the line. Lines are numbered from 1.
- Integer literal: one or more decimal digits (`0`, `42`; `007` is 7). Integers have no size limit.
- String literal: `"` ... `"`, closed on the line where it starts. Escapes: `\n` (newline), `\t`
  (tab), `\"` and `\\`. Any other backslash sequence is a syntax error, and so is a string that is
  not closed on its line.
- Identifier: `[A-Za-z_][A-Za-z0-9_]*`, unless it is a keyword.
- Keywords: `let fn return if else while for in and or not true false nil`.
- Operators and punctuation: `+ - * / % == != < <= > >= = ( ) { } [ ] , ; ..`
- Any other character outside a string or a comment is a syntax error.

## 2. Values

| type name  | values                                                        |
|------------|---------------------------------------------------------------|
| `int`      | integers                                                      |
| `string`   | immutable text                                                |
| `bool`     | `true`, `false`                                               |
| `nil`      | `nil`                                                         |
| `list`     | mutable sequence of values, shared by reference (never copied by assignment or argument passing) |
| `function` | user functions and the builtins                               |

The type names are the ones used in error messages. A bool is not an int.

## 3. Grammar

```
program    := statement*
statement  := "let" NAME "=" expr ";"
            | "fn" NAME "(" [NAME ("," NAME)*] ")" block
            | "return" [expr] ";"
            | "if" expr block ("else" "if" expr block)* ["else" block]
            | "while" expr block
            | "for" NAME "in" expr ".." expr block
            | expr "=" expr ";"          (assignment: the left side must be a NAME or an index
                                          expression x[i]; anything else is a syntax error at the "=")
            | expr ";"
block      := "{" statement* "}"

expr       := or_expr
or_expr    := and_expr ("or" and_expr)*
and_expr   := not_expr ("and" not_expr)*
not_expr   := "not" not_expr | comparison
comparison := sum [("==" | "!=" | "<" | "<=" | ">" | ">=") sum]      (does not chain: a < b < c is a syntax error)
sum        := term (("+" | "-") term)*
term       := unary (("*" | "/" | "%") unary)*
unary      := "-" unary | postfix
postfix    := primary ("(" [expr ("," expr)*] ")" | "[" expr "]")*
primary    := INT | STRING | "true" | "false" | "nil" | NAME
            | "(" expr ")"
            | "[" [expr ("," expr)*] "]"                              (list; no trailing comma)
            | "fn" "(" [NAME ("," NAME)*] ")" block                  (anonymous function)
```

A statement that starts with `fn` followed by a NAME is a function declaration; `fn` followed by
`(` starts an expression. All binary operators associate to the left. The same parameter name
twice in one parameter list is a syntax error at the second occurrence.

## 4. Scopes and statements

- The program runs in the global scope. The builtins live in a scope outside the global scope, so
  a program may define its own variable with the name of a builtin.
- Every execution of a `block` of `if`, `else` or `while` runs in a new scope nested in the current
  one. A `while` body gets a new scope for each iteration.
- `let NAME = expr;` evaluates `expr`, then defines NAME in the current scope. If NAME is already
  defined in the current scope itself (not an outer one), that is the error `'NAME' is already defined`.
  A NAME defined in an inner scope hides the outer variable until the inner scope ends.
- `NAME = expr;` evaluates `expr`, then assigns to the nearest enclosing variable called NAME; if
  there is none: `undefined variable 'NAME'`.
- `x[i] = expr;` evaluates `x`, then `i`, then `expr`, then stores into the list (section 5.4).
- `fn NAME(params) { ... }` defines NAME in the current scope exactly like `let` (same error if it
  is already defined there) with a function value whose name is NAME. The function can call itself.
- A function value remembers the scope in which it was created (lexical scoping, closures capture
  variables, not values: a later assignment to a captured variable is seen by the function, and an
  assignment made inside the function is seen outside).
- A call creates a new scope whose parent is the scope the function was created in, defines the
  parameters there and runs the statements of the body directly in that scope (the body is not
  another nested scope, so `let p = 1;` at the top of a body whose parameter is `p` is an error).
- `return expr;` ends the current call with that value; `return;` and reaching the end of the body
  return `nil`. `return` outside any function call ends the program normally.
- `if`: conditions are evaluated in order until one is `true`; its block runs. A condition that is
  not a bool is the error `condition must be bool, got TYPE`. The same holds for `while`.
- `for NAME in a .. b { ... }` evaluates `a`, then `b`, once. Both must be ints, otherwise the error
  `for bounds must be int`. The body runs for each integer from `a` up to `b - 1` (not at all when
  `a >= b`). Each iteration gets a new scope in which NAME is defined with the current number and
  the body's statements run directly in that scope. Assigning to NAME inside the body changes only
  that iteration's variable, not the sequence of numbers.

## 5. Expressions

Operands are evaluated left to right, then the operator is applied. In a call the callee is
evaluated first, then the arguments left to right.

### 5.1 Arithmetic

- `+`: int + int, string + string (concatenation), list + list (a new list).
- `-`, `*`, `/`, `%`: ints only.
- `/` truncates toward zero: `7 / 2` is `3`, `-7 / 2` is `-3`. `%` is the remainder of that
  division, so its sign follows the left operand: `-7 % 2` is `-1`, `7 % -2` is `1`.
- A zero divisor is the error `division by zero`.
- Unary `-`: int only, otherwise `unsupported operand for -: TYPE`.
- Any other combination of operand types is the error `unsupported operands for OP: TYPE and TYPE`
  (left type first), for example `unsupported operands for +: int and string`.

### 5.2 Comparison

- `<`, `<=`, `>`, `>=`: two ints, or two strings (compared character by character by code point).
  Anything else: `unsupported operands for OP: TYPE and TYPE`.
- `==`, `!=` accept any two values and never fail. Values of different types are not equal
  (`1 == true` is `false`, `"1" == 1` is `false`). Ints, strings and bools are equal by value, `nil`
  equals `nil`, two lists are equal when they have the same length and equal elements, a function
  is equal only to itself.

### 5.3 Logic

- `not x`: `x` must be a bool, otherwise `unsupported operand for not: TYPE`.
- `a and b`, `a or b`: `a` is evaluated first and must be a bool, otherwise
  `unsupported operand for and: TYPE` (or `or`). If `a` decides the result (`false` for `and`, `true`
  for `or`) then `b` is not evaluated at all. Otherwise `b` is evaluated, must be a bool too (same
  error message with its type), and is the result.

### 5.4 Indexing

- `x[i]`: `x` must be a list or a string, otherwise `cannot index TYPE`; then `i` must be an int,
  otherwise `index must be int, got TYPE`; then `0 <= i < length`, otherwise `index out of range`
  (there are no negative indices). Indexing a string gives a one-character string.
- `x[i] = v;`: `x` must be a list, otherwise `cannot assign into TYPE`; then the same two checks on `i`.

### 5.5 Calls

- Calling a value that is not a function: `not callable: TYPE`.
- A function must be called with exactly as many arguments as it has parameters, otherwise
  `NAME expects N arguments, got M` (always the word `arguments`). NAME is the function's name, or
  `<fn>` for an anonymous function.
- Call depth: user-function calls may nest 10000 deep. A call that would make the number of active
  user-function calls exceed 10000 fails with `stack overflow`. Builtin calls do not count.

## 6. Builtins

| call              | result                                                                                   |
|-------------------|------------------------------------------------------------------------------------------|
| `print(v1, ...)`  | writes the display forms (section 7) of its arguments separated by one space, then a newline; any number of arguments, also none; returns `nil` |
| `str(v)`          | the display form of `v` as a string                                                      |
| `len(v)`          | length of a string or a list; other types: `len expects string or list, got TYPE`        |
| `push(l, v)`      | appends `v` to the list `l`, returns `nil`; if `l` is not a list: `push expects list, got TYPE` |
| `int(v)`          | an int is returned unchanged; a string made of an optional `-` followed by one or more digits is converted; any other string: `cannot convert to int: TEXT` (TEXT is the string itself); other types: `int expects string or int, got TYPE` |

A builtin called with the wrong number of arguments fails like a user function
(`len expects 1 arguments, got 2`). The name of a builtin function value is the builtin's name.

## 7. Display form

- int: decimal digits, `-` first when negative. string: its characters. bool: `true` / `false`.
  nil: `nil`. function: `<fn NAME>`, or `<fn>` when anonymous.
- list: `[`, the elements separated by `, `, `]`. Inside a list a string element is shown in double
  quotes, with `"`, `\`, newline and tab written as the escapes of section 1; all other elements
  use their display form (nested lists follow the same rule). The empty list is `[]`.

## 8. Errors

**Syntax errors.** The whole program is checked before anything runs. If it is not a valid
program, `run` returns exactly `error: line N: syntax error` followed by a newline, and nothing
else (no output of statements before the error). N is the line of the first token that cannot
continue a valid program; when the program ends too early it is the line of the last token of the
program; for an invalid string literal or an illegal character it is the line that contains it.
When a program has several such problems, the one that comes first in the source is reported.

**Runtime errors.** The program stops at the first runtime error. `run` returns everything
printed so far, followed by the line `error: line N: MESSAGE` and a newline. MESSAGE is one of the
messages quoted in sections 4 to 6, and N is the line of this token:

| error                                                        | N is the line of                          |
|--------------------------------------------------------------|-------------------------------------------|
| `undefined variable 'NAME'`                                  | the NAME that could not be found          |
| `'NAME' is already defined`                                  | the NAME after `let` / `fn`               |
| operator errors of 5.1 to 5.3, `division by zero`            | the operator token                        |
| `condition must be bool, got TYPE`                           | the `if` or `while` keyword of that condition |
| `for bounds must be int`                                     | the `for` keyword                         |
| every error of a call (5.5 and section 6)                    | the `(` that opens the argument list      |
| every error of indexing (5.4)                                | the `[` of the index                      |

## 9. Limits used by the tests

Programs print at most a few thousand lines, loop at most 100 000 times in total and nest calls as
deep as section 5.5 allows. Each program must finish within 10 seconds.

## 10. Example

```
fn make_counter() {
    let n = 0;
    return fn() { n = n + 1; return n; };
}
let c = make_counter();
c();
print("count", c(), [1, "two", [true, nil]]);
print(10 / 0);
print("never");
```

`run` returns:

```
count 2 [1, "two", [true, nil]]
error: line 8: division by zero
```
''',
            'test_examples.py': r'''"""Three examples of the behaviour spec.md describes: python3 -m unittest test_examples.py"""
import unittest

from interp import run


class Examples(unittest.TestCase):
    def test_spec_example(self):
        program = (
            'fn make_counter() {\n'
            '    let n = 0;\n'
            '    return fn() { n = n + 1; return n; };\n'
            '}\n'
            'let c = make_counter();\n'
            'c();\n'
            'print("count", c(), [1, "two", [true, nil]]);\n'
            'print(10 / 0);\n'
            'print("never");\n')
        self.assertEqual(run(program), 'count 2 [1, "two", [true, nil]]\nerror: line 8: division by zero\n')

    def test_syntax_error_prints_nothing_else(self):
        self.assertEqual(run('print("a");\nlet x = ;\n'), "error: line 2: syntax error\n")

    def test_sum_loop(self):
        self.assertEqual(run("let s = 0;\nfor i in 1 .. 5 { s = s + i; }\nprint(s, -7 / 2);\n"), "10 -3\n")


if __name__ == "__main__":
    unittest.main()
''',
        },
        "unchanged": ['spec.md', 'test_examples.py'],
        "check": r'''CASES = []


def T(name, program, expected):
    """program and expected both start with a newline that is dropped (so line 1 is the first line written)"""
    assert program[:1] == "\n" and expected[:1] == "\n"
    CASES.append((name, program[1:], expected[1:]))


T("arith_basic", r"""
print(1 + 2 * 3, (1 + 2) * 3, 10 - 4 - 3, 2 * 3 % 4);
print(7 / 2, -7 / 2, 7 / -2, -7 / -2);
print(7 % 2, -7 % 2, 7 % -2, -7 % -2);
print(- -3, 2 - -3, -2 * -3, 100000000000 * 100000000000);
""", r"""
7 9 3 2
3 -3 -3 3
1 -1 1 -1
3 5 6 10000000000000000000000
""")

T("strings_display", r"""
let s = "a\"b\\c";
print(s, len(s));
print(["x\ty", "line\nbreak", s], []);
print(str(12) + "!", str([1, "a"]), len(str([1, "a"])));
print("abc"[1], len(""), "" + "" == "");
print(str(nil), str(true) + str(false), [nil, true]);
""", r"""
a"b\c 5
["x\ty", "line\nbreak", "a\"b\\c"] []
12! [1, "a"] 8
b 0 true
nil truefalse [nil, true]
""")

T("comparison_equality", r"""
print(1 < 2, 2 <= 2, 3 > 4, "abc" < "abd", "Z" < "a", "ab" < "abc");
print(1 == 1, 1 == true, "1" == 1, nil == nil, nil == false, [1, [2, "x"]] == [1, [2, "x"]]);
print([1, 2] != [1, 2, 3], [true] == [1], "a" != "a");
let f = fn(x) { return x; };
let g = fn(x) { return x; };
let h = f;
print(f == g, f == h, print == print, f != g);
""", r"""
true true false true true true
true false false true false true
true false false
false true true true
""")

T("logic_short_circuit", r"""
fn noisy(tag, v) { print("eval", tag); return v; }
print(noisy(1, false) and noisy(2, true));
print(noisy(3, true) or noisy(4, false));
print(noisy(5, true) and noisy(6, false) or noisy(7, true));
print(not true or true, not (true or true), not not false);
print(false and 1, true or nil);
print(true and 1);
""", r"""
eval 1
false
eval 3
true
eval 5
eval 6
eval 7
true
true false false
false true
error: line 7: unsupported operand for and: int
""")

T("precedence", r"""
print(not 1 == 2, 1 + 2 == 3 and 2 * 2 == 4, -2 * 3 + 1, -(2 + 3) * 2);
print(1 - 2 - 3, 24 / 4 / 2, 2 * 3 % 4 * 5, 17 % 5 % 2);
let a = [10, 20, 30];
print(-a[1], a[0] + a[2] * 2, a[1 + 1] - -a[0]);
""", r"""
true true -5 -10
-4 3 10 0
-20 70 40
""")

T("scoping_shadow", r"""
let x = 1;
if true {
    let x = x + 10;
    print(x);
    if true { x = x + 1; let x = "inner"; print(x); }
    print(x);
}
print(x);
let len = 3;
print(len + 1);
fn f() { let str = "s"; return str; }
print(f(), str(42));
""", r"""
11
inner
12
1
4
s 42
""")

T("redefinition", r"""
let a = 1;
print("one");
let
  a = 2;
""", r"""
one
error: line 4: 'a' is already defined
""")

T("param_redefinition", r"""
fn f(p) {
    print(p);
    let p = 2;
    return p;
}
f(1);
""", r"""
1
error: line 3: 'p' is already defined
""")

T("fn_redefinition", r"""
fn f() { return 1; }
print(f());
fn f() { return 2; }
""", r"""
1
error: line 3: 'f' is already defined
""")

T("closures_loops", r"""
let fs = [];
for i in 0 .. 3 { push(fs, fn() { return i * 10; }); }
print(fs[0](), fs[1](), fs[2]());
let gs = [];
let j = 0;
while j < 3 {
    let k = j;
    push(gs, fn() { return [j, k]; });
    j = j + 1;
}
print(gs[0](), gs[1](), gs[2]());
""", r"""
0 10 20
[3, 0] [3, 1] [3, 2]
""")

T("closures_shared_state", r"""
fn make() {
    let n = 0;
    let inc = fn() { n = n + 1; return n; };
    let get = fn() { return n; };
    return [inc, get];
}
let a = make();
let b = make();
a[0](); a[0](); b[0]();
print(a[1](), b[1]());
let total = 0;
fn add(k) { total = total + k; }
for i in 1 .. 5 { add(i); }
print(total);
""", r"""
2 1
10
""")

T("for_semantics", r"""
let n = 3;
for i in 0 .. n { n = 10; i = i + 100; print(i); }
for i in 5 .. 5 { print("no"); }
for i in 3 .. 1 { print("no"); }
for i in -2 .. 1 { print(i); }
print(n);
for q in 0 .. 2 { let q = 1; }
""", r"""
100
101
102
-2
-1
0
10
error: line 7: 'q' is already defined
""")

T("while_scope", r"""
let i = 0;
let acc = [];
while i < 3 {
    let sq = i * i;
    push(acc, sq);
    i = i + 1;
}
print(acc, i);
print(sq);
""", r"""
[0, 1, 4] 3
error: line 9: undefined variable 'sq'
""")

T("recursion", r"""
fn fib(n) { if n < 2 { return n; } return fib(n - 1) + fib(n - 2); }
fn even(n) { if n == 0 { return true; } return odd(n - 1); }
fn odd(n) { if n == 0 { return false; } return even(n - 1); }
print(fib(20), even(10), odd(7), even(7));
fn fact(n) { if n == 0 { return 1; } return n * fact(n - 1); }
print(fact(25));
""", r"""
6765 true true false
15511210043330985984000000
""")

T("deep_recursion", r"""
fn depth(n) { if n == 0 { return 0; } return 1 + depth(n - 1); }
print(depth(9999));
""", r"""
9999
""")

T("stack_overflow_exact", r"""
fn depth(n) {
    if n == 0 { return 0; }
    return 1 +
        depth(n - 1);
}
print("start");
print(depth(10000));
""", r"""
start
error: line 4: stack overflow
""")

T("stack_overflow_endless", r"""
fn loop(n) { return loop(n + 1); }
print("a");
loop(0);
print("b");
""", r"""
a
error: line 1: stack overflow
""")

T("depth_is_released", r"""
fn depth(n) { if n == 0 { return 0; } return 1 + depth(n - 1); }
print(depth(6000) + depth(6000));
print(len(str(depth(9000))));
fn wrap() {
    return depth(9999);
}
print(wrap());
""", r"""
12000
4
error: line 1: stack overflow
""")

T("first_class_functions", r"""
fn compose(f, g) { return fn(x) { return f(g(x)); }; }
fn twice(f) { return compose(f, f); }
let inc = fn(x) { return x + 1; };
print(twice(twice(inc))(0), compose(str, inc)(41) + "!");
print(fn(a, b) { return a * b; }(6, 7));
fn noret() { }
fn early(x) { if x > 0 { return "pos"; } }
print(noret(), early(1), early(-1));
print(inc, compose, print, [len]);
""", r"""
4 42!
42
nil pos nil
<fn> <fn compose> <fn print> [<fn len>]
""")

T("return_from_loops", r"""
fn find(xs, target) {
    for i in 0 .. len(xs) {
        if xs[i] == target { return i; }
    }
    return -1;
}
fn first_big(xs) {
    let i = 0;
    while true {
        if xs[i] > 10 { return xs[i]; }
        i = i + 1;
    }
}
print(find([4, 5, 6], 6), find([4, 5, 6], 9), first_big([1, 20, 30]));
""", r"""
2 -1 20
""")

T("top_level_return", r"""
print("a");
if true { return; }
print("b");
""", r"""
a
""")

T("lists_shared", r"""
let a = [1, 2];
let b = a;
push(b, 3);
a[0] = "z";
print(a, b, a == b, len(a));
let c = a + [4];
push(c, 5);
print(a, c);
let grid = [[0, 0], [0, 0]];
grid[1][0] = 7;
print(grid, grid[1][0] + 1);
fn fill(xs, v) { for i in 0 .. len(xs) { xs[i] = v; } }
fill(a, 0);
print(b);
""", r"""
["z", 2, 3] ["z", 2, 3] true 3
["z", 2, 3] ["z", 2, 3, 4, 5]
[[0, 0], [7, 0]] 8
[0, 0, 0]
""")

T("index_out_of_range", r"""
let a = [1, 2, 3];
print(a[2]);
print(a[3]);
""", r"""
3
error: line 3: index out of range
""")

T("index_negative", r"""
let a = [1, 2, 3];
print("abc"[2]);
print(a
  [0 - 1]);
""", r"""
c
error: line 4: index out of range
""")

T("index_type", r"""
print("abc"["1"]);
""", r"""
error: line 1: index must be int, got string
""")

T("index_target", r"""
let n = 5;
print(n[0]);
""", r"""
error: line 2: cannot index int
""")

T("index_check_order", r"""
print(nil["a"]);
""", r"""
error: line 1: cannot index nil
""")

T("index_assign_string", r"""
let s = "abc";
s[0] = "x";
""", r"""
error: line 2: cannot assign into string
""")

T("index_assign_range", r"""
let xs = [1];
xs[0] = 5;
print(xs);
xs[1] = 6;
""", r"""
[5]
error: line 4: index out of range
""")

T("type_error_bool_plus", r"""
print("ok" + "ay");
print(true + true);
""", r"""
okay
error: line 2: unsupported operands for +: bool and bool
""")

T("type_error_list_less", r"""
let x = [1] + [2];
print(x);
print(x
    <
    [3]);
""", r"""
[1, 2]
error: line 4: unsupported operands for <: list and list
""")

T("type_error_neg", r"""
print(-"x");
""", r"""
error: line 1: unsupported operand for -: string
""")

T("type_error_mul", r"""
let t = true;
print(not t, 3 * "ab");
""", r"""
error: line 2: unsupported operands for *: int and string
""")

T("type_error_not", r"""
print(not false);
print(not 0);
""", r"""
true
error: line 2: unsupported operand for not: int
""")

T("division_by_zero_line", r"""
let a = 10;
let b = a - 10;
print(a % 3);
print(a %
      b);
""", r"""
1
error: line 4: division by zero
""")

T("division_type_before_zero", r"""
print("a" / 0);
""", r"""
error: line 1: unsupported operands for /: string and int
""")

T("condition_if", r"""
let n = 3;
if n > 2 { print("big"); }
if n { print("x"); }
""", r"""
big
error: line 3: condition must be bool, got int
""")

T("condition_else_if", r"""
let v = nil;
if false {
    print(1);
} else
if v {
    print(2);
}
""", r"""
error: line 5: condition must be bool, got nil
""")

T("condition_while", r"""
let i = 0;
while i < 2 { print(i); i = i + 1; }
while "yes" { print("x"); }
""", r"""
0
1
error: line 3: condition must be bool, got string
""")

T("for_bounds", r"""
for i in 0 .. 2 { print(i); }
for i in 0 .. "3" { print(i); }
""", r"""
0
1
error: line 2: for bounds must be int
""")

T("arity_user", r"""
fn add(a, b) { return a + b; }
print(add(1, 2));
print(add(1));
""", r"""
3
error: line 3: add expects 2 arguments, got 1
""")

T("arity_anonymous", r"""
let f = fn(x) { return x; };
f();
""", r"""
error: line 2: <fn> expects 1 arguments, got 0
""")

T("not_callable", r"""
fn f(x) { return nil; }
f(1)
  (2);
""", r"""
error: line 3: not callable: nil
""")

T("builtin_arity", r"""
print(len("a", "b"));
""", r"""
error: line 1: len expects 1 arguments, got 2
""")

T("builtin_len_type", r"""
print(len("abc"), len([1, [2, 3]]));
print(len(5));
""", r"""
3 2
error: line 2: len expects string or list, got int
""")

T("builtin_push_type", r"""
push(1, 2);
""", r"""
error: line 1: push expects list, got int
""")

T("builtin_int", r"""
print(int("42") + 1, int("-17"), int(5), int("007"), int("-0"));
print(int("12a"));
""", r"""
43 -17 5 7 0
error: line 2: cannot convert to int: 12a
""")

T("builtin_int_plus_sign", r"""
print(int("+5"));
""", r"""
error: line 1: cannot convert to int: +5
""")

T("builtin_int_bool", r"""
print(int(true));
""", r"""
error: line 1: int expects string or int, got bool
""")

T("undefined_variable_line", r"""
let a = 1;
print(a);
print(a +
   bb);
""", r"""
1
error: line 4: undefined variable 'bb'
""")

T("assign_evaluates_value_first", r"""
count = 1 / 0;
""", r"""
error: line 1: division by zero
""")

T("assign_undefined", r"""
let x = 1;
if true { let y = 2; }
y = 3;
""", r"""
error: line 3: undefined variable 'y'
""")

T("late_binding_of_globals", r"""
fn a() { return b(); }
fn b() { return 7; }
print(a());
print(c());
fn c() { return 1; }
""", r"""
7
error: line 4: undefined variable 'c'
""")

T("lexical_not_dynamic", r"""
let x = "global";
fn show() { return x; }
fn caller() { let x = "local"; return show(); }
print(caller());
fn leak() { let secret = 1; return 0; }
leak();
print(secret);
""", r"""
global
error: line 7: undefined variable 'secret'
""")

T("syntax_missing_semicolon", r"""
print("before");
let x = 1
print(x);
""", r"""
error: line 3: syntax error
""")

T("syntax_premature_end", r"""
print("a");
fn f() {
    print("b");


# the end
""", r"""
error: line 3: syntax error
""")

T("syntax_chained_comparison", r"""
print(1);
print(1 < 2
   < 3);
""", r"""
error: line 3: syntax error
""")

T("syntax_assignment_target", r"""
fn f(x) { return x; }
f(1)
  = 3;
""", r"""
error: line 3: syntax error
""")

T("syntax_bad_escape", r"""
print("ok");
let s = "abc\q";
""", r"""
error: line 2: syntax error
""")

T("syntax_unterminated_string", r"""
let a = 1;
let b = "open;
print(a);
""", r"""
error: line 2: syntax error
""")

T("syntax_illegal_character", r"""
print(1);
let a = 3 & 4;
""", r"""
error: line 2: syntax error
""")

T("syntax_first_problem_wins", r"""
print("x");
let a = ;
let b = "unterminated;
""", r"""
error: line 2: syntax error
""")

T("syntax_duplicate_parameter", r"""
fn f(a,
     b,
     a) { return a; }
""", r"""
error: line 3: syntax error
""")

T("syntax_trailing_comma", r"""
let xs = [1, 2,
];
""", r"""
error: line 2: syntax error
""")

T("syntax_not_inside_sum", r"""
let t = 1 +
   not true;
""", r"""
error: line 2: syntax error
""")

T("evaluation_order", r"""
fn t(tag) { print(tag); return 1; }
let xs = [t("a"), t("b")];
print(t("c") + t("d") * t("e"));
fn pick() { print("callee"); return fn(a, b) { return a - b; }; }
print(pick()(t("x"), t("y") + 1));
let ys = [0, 0];
ys[t("i")] = t("v");
print(ys);
""", r"""
a
b
c
d
e
2
callee
x
y
-1
i
v
[0, 1]
""")

T("loops_100k", r"""
let s = 0;
let i = 0;
while i < 60000 {
    if i % 3 == 0 { s = s + i; } else { s = s - 1; }
    i = i + 1;
}
for k in 0 .. 40000 { s = s + k % 7; }
print(s);
""", r"""
600049995
""")

T("string_ops", r"""
let s = "hello";
let out = "";
for i in 0 .. len(s) { out = s[i] + out; }
print(out, out == "olleh", "a" + "b" + str(1 + 2));
print("b" > "a", "abc" >= "abc", "" < "a", "B" < "a");
fn join(xs, sep) {
    let r = "";
    for i in 0 .. len(xs) {
        if i > 0 { r = r + sep; }
        r = r + str(xs[i]);
    }
    return r;
}
print(join([1, "two", [3]], "-"));
""", r"""
olleh true ab3
true true true true
1-two-[3]
""")

T("comments_and_spacing", r"""
# leading comment
let a = 007; # trailing
let b=a+1;print(a,b);   # no spaces
print ( "#not a comment" ) ;
print("tab\there"[3] == "\t", 0 == 00);
""", r"""
7 8
#not a comment
true true
""")

T("nested_functions", r"""
fn outer() {
    fn helper(n) { if n == 0 { return "done"; } return helper(n - 1); }
    let x = "captured";
    fn show() { return x; }
    x = "changed";
    return [helper(3), show()];
}
print(outer());
print(helper);
""", r"""
["done", "changed"]
error: line 9: undefined variable 'helper'
""")

T("higher_order", r"""
fn map(f, xs) { let r = []; for i in 0 .. len(xs) { push(r, f(xs[i])); } return r; }
fn fold(f, acc, xs) { for i in 0 .. len(xs) { acc = f(acc, xs[i]); } return acc; }
let sq = map(fn(x) { return x * x; }, [1, 2, 3, 4]);
print(sq, fold(fn(a, b) { return a + b; }, 0, sq));
let adders = map(fn(n) { return fn(x) { return x + n; }; }, [1, 10]);
print(adders[0](5), adders[1](5), map(str, [1, true, nil, "s"]));
""", r"""
[1, 4, 9, 16] 30
6 15 ["1", "true", "nil", "s"]
""")

T("comment_only_program", r"""
# nothing to do
""", r"""
""")

T("print_forms", r"""
print();
print(1, "", "a", true, nil, [], [[]]);
print("a" + "b", 3 - 5, 0 - 0);
let xs = [];
print(push(xs, 1), print("side"), xs);
""", r"""

1  a true nil [] [[]]
ab -2 0
side
nil nil [1]
""")

T("error_inside_function", r"""
fn safe_div(a, b) {
    return a /
        b;
}
print(safe_div(9, 3));
print(safe_div(1, 0));
""", r"""
3
error: line 2: division by zero
""")

T("equality_mixed", r"""
print(nil == 0, "" == nil, [] == [], [[]] == [[]], [1] == ["1"], true != false);
print(nil < 1);
""", r"""
false false true true false true
error: line 2: unsupported operands for <: nil and int
""")

T("else_if_chain", r"""
fn grade(n) {
    if n >= 90 { return "A"; } else if n >= 80 { return "B"; } else if n >= 70 { return "C"; } else { return "F"; }
}
print(grade(95), grade(85), grade(75), grade(10));
let r = [];
for i in 0 .. 4 {
    if i == 0 { push(r, "zero"); }
    else if i == 1 { push(r, "one"); }
    else { push(r, i); }
}
print(r);
""", r"""
A B C F
["zero", "one", 2, 3]
""")

T("logic_right_operand", r"""
print(true and
    nil);
""", r"""
error: line 1: unsupported operand for and: nil
""")

T("logic_left_operand", r"""
print(false or false, true and true);
print(1 or true);
""", r"""
false true
error: line 2: unsupported operand for or: int
""")

DRIVER = ("import json, sys\nimport interp\nr = interp.run(sys.argv[1])\n"
          "assert isinstance(r, str), 'run() must return a str'\nprint(json.dumps(r))\n")


def program(src, expected):
    got = py_json(DRIVER, timeout=12, args=[src])
    assert got == expected, "expected %r, got %r" % (expected[-150:], got[-150:])


for name, src, expected in CASES:
    case(name, program, src, expected)
case("empty_program", program, "", "")
finish()
''',
    },
    # ==================== refactor_split ====================
    {
        "id": 'refactor_split',
        "prompt": ("inventory.py is a 590-line legacy module that keeps a warehouse's stock and prices orders with "
                   'module-level global state and error codes. Refactor it into the package stockroom/ exactly as '
                   'REFACTOR.md specifies (module layout, the Warehouse and PricingPolicy classes, the exceptions '
                   'that replace the legacy error codes, the report and scanner-command functions), keeping every '
                   'computed value identical to the legacy code. inventory.py must remain as a thin compatibility '
                   'facade of at most 150 lines over one default Warehouse, so that test_inventory.py still passes '
                   'unchanged (python3 -m unittest test_inventory). Warehouse objects must be fully independent of '
                   'each other, the stockroom package may not keep mutable module-level state, and the one behaviour'
                   ' change REFACTOR.md asks for (the shared default extras list of price_order) must be made in '
                   'both the new API and the facade. Do not change test_inventory.py or REFACTOR.md. Hidden tests '
                   'compare the new API and the facade against the original module on long operation sequences, '
                   'including invalid calls, so read the legacy code carefully for the order of its checks.'),
        "files": {
            'REFACTOR.md': r'''# Refactoring `inventory.py` into the `stockroom` package

`inventory.py` grew for years: module globals, copy-pasted checks, error codes of three different kinds.
We want a package with objects and exceptions, and we want to keep every number the old code computes.

## 1. The rule: same behaviour, new shape

Every value the new API returns must be exactly what the legacy function returns for the same sequence of
operations: FIFO lots, the cost booked for found goods, half-up rounding in integer cents, quantity
discount before tax, tax not reduced by the customer tier discount, the name of the first delivery
staying, the text of the report, the order in which arguments are checked. When several things are wrong
with a call, the check the legacy code makes first decides the result. Read the legacy code for the
details; this document only fixes the new names.

`bool` values and floats are not integers anywhere (the legacy code tests `type(x) != int`).

There is exactly one intended change of behaviour: `price_order` has a mutable default argument, so the
handling surcharge of one call leaks into later calls that pass no `extras`. In the new API **and** in the
facade a call without extras always starts from no extras, and a list passed by the caller is never
modified.

## 2. Layout

```
stockroom/__init__.py    exports every public name listed below
stockroom/errors.py      the exceptions
stockroom/pricing.py     PricingPolicy
stockroom/warehouse.py   Warehouse, Movement
stockroom/reports.py     low_stock, stock_report
stockroom/commands.py    run_command
inventory.py             compatibility facade (section 8)
```

`from stockroom import X` must work for: `Warehouse`, `Movement`, `PricingPolicy`, `low_stock`,
`stock_report`, `run_command` and every exception of section 3.

## 3. Exceptions (`stockroom/errors.py`)

| exception           | base classes                 | replaces the legacy result |
|---------------------|------------------------------|----------------------------|
| `StockroomError`    | `Exception`                  | (base class of all below) |
| `InvalidSku`        | `StockroomError, ValueError` | `add_item` -1 |
| `InvalidQuantity`   | `StockroomError, ValueError` | `add_item` -2, `"ERR:qty"`, `"ERR:qty:<sku>"`, a bad quantity or threshold where the legacy function returns `False` or `None` |
| `InvalidCost`       | `StockroomError, ValueError` | `add_item` -3, a bad price in `set_price` |
| `UnknownCategory`   | `StockroomError, KeyError`   | `add_item` -4 |
| `CategoryMismatch`  | `StockroomError`             | `add_item` -5 |
| `UnknownSku`        | `StockroomError, KeyError`   | `"ERR:unknown"`, `"ERR:unknown:<sku>"`, -1 from `on_hand` / `available` / `get_price`, an unknown sku where the legacy function returns `False` or `None` |
| `InsufficientStock` | `StockroomError`             | `"ERR:short"`, `"ERR:short:<sku>"`, `"ERR:reserved"`, `reserve` / `release` returning `False` because of the quantities |
| `InvalidTier`       | `StockroomError, ValueError` | `"ERR:tier"` |
| `EmptyOrder`        | `StockroomError, ValueError` | `"ERR:empty"` |
| `DuplicateLine`     | `StockroomError`             | `"ERR:dup:<sku>"` |
| `InvalidConfig`     | `StockroomError, ValueError` | `set_tax` / `set_tiers` returning `False` |

Every exception instance has an attribute `sku`. `UnknownSku`, `InsufficientStock`, `DuplicateLine` and
`InvalidQuantity` raised by a `Warehouse` method carry the sku the call (or the order line) was about; for
the other exceptions the value of `sku` is not specified. A call that raises changes nothing.

Where one legacy result stood for several causes (for example `reserve` returning `False`), the new code
raises the exception of the check that fails first in the legacy code: unknown sku, then bad quantity,
then stock.

## 4. `PricingPolicy` (`stockroom/pricing.py`)

```python
PricingPolicy(tax_bp=None, bulk_tiers=None, markup_pct=40, shipping_flat=599, free_shipping_over=10000)
```

Holds what the legacy `_CFG` holds for pricing. Defaults are the legacy defaults.

- `tax_bp`: dict category -> basis points. The policy keeps its own copy of the argument (default
  `{"general": 2000, "food": 700, "books": 0}`). Its keys are the valid categories.
- `bulk_tiers`: a tuple of `(min_qty, percent)` tuples, built from any iterable of pairs (default
  `((10, 5), (50, 10), (100, 15))`).
- `markup_pct`, `shipping_flat`, `free_shipping_over`: plain int attributes; they may be assigned later.
- The constructor raises `InvalidConfig` for a tax table or tiers that `set_tax` / `set_bulk_tiers` would
  reject and for a `markup_pct`, `shipping_flat` or `free_shipping_over` that is not an int >= 0.

Methods:

- `set_tax(category, bp) -> None`: legacy `set_tax`; `InvalidConfig` where that returns `False`.
- `set_bulk_tiers(tiers) -> None`: legacy `set_tiers`; `InvalidConfig` where that returns `False`.
- `bulk_discount_pct(qty) -> int`: percent off an order line of `qty` pieces.
- `default_price(unit_cost) -> int`: sell price of an item without a fixed price.
- `tax(category, amount) -> int`: tax on a line amount.
- `shipping(tier, amount) -> int`: shipping for a customer tier and the order amount after all discounts.

The customer tiers (`std`, `gold`, `staff`), their percentages and the handling surcharge stay fixed
constants.

## 5. `Warehouse` (`stockroom/warehouse.py`)

```python
Warehouse(policy=None, low_stock_default=5)
```

One independent warehouse: its own stock, movement log (sequence numbers start at 1) and policy.
Attributes: `policy` (the `PricingPolicy` passed in, or a new default one for this warehouse) and
`low_stock_default` (plain int attribute, the legacy config key `low`).

| method | legacy function | returns |
|--------|-----------------|---------|
| `receive(sku, name, qty, unit_cost, category="general")` | `add_item` | `None` |
| `ship(sku, qty)` | `remove_item` | cost of the goods shipped |
| `on_hand(sku)`, `available(sku)` | same names | int |
| `reserve(sku, qty)`, `release(sku, qty)` | same names | `None` |
| `set_min(sku, n)`, `set_price(sku, cents)` | same names | `None` |
| `price_of(sku)` | `get_price` | int |
| `adjust(sku, new_qty, reason="count")` | `adjust` | the difference (0 when nothing changes) |
| `value(category=None)` | `stock_value` | int |
| `history(sku=None)` | `history` | a new list of `Movement` |
| `quote(lines, tier="std", extras=None)` | `price_order` | the dict `price_order` returns |
| `place_order(lines, tier="std")` | `place_order` | the dict `place_order` returns |

`Movement` is a named tuple with the fields `seq, kind, sku, qty, note`; it compares equal to the tuple the
legacy log holds.

`lines` is a list or tuple of `(sku, qty)` pairs. `extras` is `None` or an iterable of `(label, cents)`
pairs; the `"extras"` entry of the result is a new list of `(label, cents)` tuples (the caller's extras,
then the handling surcharge if it applies).

## 6. Reports (`stockroom/reports.py`)

- `low_stock(warehouse) -> list` : what the legacy `low_stock()` returns.
- `stock_report(warehouse) -> str` : what the legacy `report()` returns.

## 7. Scanner commands (`stockroom/commands.py`)

`run_command(warehouse, text) -> str` : the legacy `do(cmd)`, with exactly the same answer strings.

## 8. The facade

`inventory.py` stays importable and keeps every public function with its signature and its legacy
results (codes, strings, `False`, `None`, plain tuples in `history()`), so that `test_inventory.py`
passes unchanged: `reset`, `set_config`, `get_config`, `set_tax`, `set_tiers`, `add_item`, `remove_item`,
`on_hand`, `available`, `reserve`, `release`, `set_min`, `set_price`, `get_price`, `adjust`,
`stock_value`, `history`, `low_stock`, `report`, `price_order`, `place_order`, `do`.

It must be a thin layer: at most 150 lines, importing from `stockroom`, all work done by one default
`Warehouse` that `reset()` replaces with a new one. The only difference to the old module is the
`price_order` fix of section 1.

## 9. Structural rules

- No module in `stockroom/` keeps mutable module-level state: no module-level assignment of a list, dict
  or set (literal, comprehension, or a call of `list`, `dict`, `set`, `defaultdict`, `OrderedDict`,
  `deque`, `Counter`); constants are tuples, frozensets, numbers or strings. `__all__` is exempt.
  The same holds for `inventory.py`, whose only state is the default `Warehouse`.
- No function in `stockroom/` uses a `global` statement.
- `stockroom` does not import `inventory`.
- Two `Warehouse` objects never share anything: not stock, not the log, not the policy unless the same
  policy object is passed to both.
- Standard library only.
''',
            'inventory.py': r'''# inventory.py -- stock keeping and order pricing for the shop back office
#
# history:
#   2014  first version (stock only)
#   2016  pricing moved in here from the till scripts
#   2017  reservations, FIFO lots (accounting asked for it)
#   2019  text commands for the handheld scanners
#
# all money is integer cents. all rounding is "half up". do not use floats in here!
#
# NOTE: everything lives in module globals, call reset() between jobs.

_STOCK = {}        # sku -> item dict
_LOG = []          # movement log: (seq, kind, sku, qty, note)
_SEQ = [0]         # list so we do not need "global" everywhere
_CFG = {
    "low": 5,                  # default low stock threshold
    "markup_pct": 40,          # default sell price = last cost + 40%
    "ship_flat": 599,
    "ship_free_over": 10000,
    "tax": {"general": 2000, "food": 700, "books": 0},      # basis points per category
    "tiers": [(10, 5), (50, 10), (100, 15)],                # (min qty, percent off) per order line
}
TIER_DISC = {"std": 0, "gold": 3, "staff": 20}               # customer tier -> percent off the order
HANDLING_FEE = 250
HANDLING_OVER = 100


def reset():
    global _STOCK, _LOG
    _STOCK = {}
    _LOG = []
    _SEQ[0] = 0
    _CFG["low"] = 5
    _CFG["markup_pct"] = 40
    _CFG["ship_flat"] = 599
    _CFG["ship_free_over"] = 10000
    _CFG["tax"] = {"general": 2000, "food": 700, "books": 0}
    _CFG["tiers"] = [(10, 5), (50, 10), (100, 15)]


def _log(kind, sku, qty, note):
    _SEQ[0] = _SEQ[0] + 1
    _LOG.append((_SEQ[0], kind, sku, qty, note))


# ---------------------------------------------------------------- config

def set_config(key, value):
    if key != "low" and key != "markup_pct" and key != "ship_flat" and key != "ship_free_over":
        return False
    if type(value) != int:
        return False
    if value < 0:
        return False
    _CFG[key] = value
    return True


def get_config(key):
    if key != "low" and key != "markup_pct" and key != "ship_flat" and key != "ship_free_over":
        return None
    return _CFG[key]


def set_tax(cat, bp):
    # bp = basis points, 2000 = 20%
    if type(cat) != str or cat == "":
        return False
    if type(bp) != int:
        return False
    if bp < 0 or bp > 10000:
        return False
    _CFG["tax"][cat] = bp
    return True


def set_tiers(tiers):
    # list of (min qty, percent), min qty strictly ascending
    new = []
    last = 0
    try:
        for t in tiers:
            if len(t) != 2:
                return False
            m = t[0]
            p = t[1]
            if type(m) != int or type(p) != int:
                return False
            if m < 1 or m <= last:
                return False
            if p < 0 or p > 100:
                return False
            last = m
            new.append((m, p))
    except TypeError:
        return False
    _CFG["tiers"] = new
    return True


# ---------------------------------------------------------------- stock

def add_item(sku, name, qty, unit_cost, cat="general"):
    """receive goods. returns 0 or a negative error code:
       -1 bad sku, -2 bad qty, -3 bad cost, -4 unknown category, -5 category differs from the existing item"""
    if type(sku) != str:
        return -1
    if sku == "" or len(sku) > 10:
        return -1
    for ch in sku:
        if ch == " " or ch == "\t":
            return -1
    if type(qty) != int:
        return -2
    if qty <= 0:
        return -2
    if type(unit_cost) != int:
        return -3
    if unit_cost < 0:
        return -3
    if cat not in _CFG["tax"]:
        return -4
    if sku in _STOCK:
        it = _STOCK[sku]
        if it["cat"] != cat:
            return -5
        # every delivery is its own lot (FIFO), the name of the first delivery stays (ticket 311)
        it["lots"].append([qty, unit_cost])
        it["last_cost"] = unit_cost
    else:
        it = {}
        it["name"] = name
        it["cat"] = cat
        it["lots"] = [[qty, unit_cost]]
        it["res"] = 0
        it["min"] = None
        it["price"] = None
        it["last_cost"] = unit_cost
        _STOCK[sku] = it
    _log("IN", sku, qty, "lot@%d" % unit_cost)
    return 0


def remove_item(sku, qty):
    """ship goods, oldest lot first. returns the cost of the goods shipped, or an "ERR:..." string"""
    if sku not in _STOCK:
        return "ERR:unknown"
    if type(qty) != int:
        return "ERR:qty"
    if qty <= 0:
        return "ERR:qty"
    it = _STOCK[sku]
    tot = 0
    for l in it["lots"]:
        tot = tot + l[0]
    if tot - it["res"] < qty:
        return "ERR:short"
    cost = 0
    need = qty
    while need > 0:
        l = it["lots"][0]
        if l[0] <= need:
            cost = cost + l[0] * l[1]
            need = need - l[0]
            it["lots"].pop(0)
        else:
            cost = cost + need * l[1]
            l[0] = l[0] - need
            need = 0
    _log("OUT", sku, qty, "ship")
    return cost


def on_hand(sku):
    if sku not in _STOCK:
        return -1
    tot = 0
    for l in _STOCK[sku]["lots"]:
        tot = tot + l[0]
    return tot


def available(sku):
    if sku not in _STOCK:
        return -1
    tot = 0
    for l in _STOCK[sku]["lots"]:
        tot = tot + l[0]
    return tot - _STOCK[sku]["res"]


def reserve(sku, qty):
    if sku not in _STOCK:
        return False
    if type(qty) != int:
        return False
    if qty <= 0:
        return False
    it = _STOCK[sku]
    tot = 0
    for l in it["lots"]:
        tot = tot + l[0]
    if tot - it["res"] < qty:
        return False
    it["res"] = it["res"] + qty
    _log("RES", sku, qty, "")
    return True


def release(sku, qty):
    if sku not in _STOCK:
        return False
    if type(qty) != int:
        return False
    if qty <= 0:
        return False
    it = _STOCK[sku]
    if qty > it["res"]:
        return False
    it["res"] = it["res"] - qty
    _log("REL", sku, qty, "")
    return True


def set_min(sku, n):
    if sku not in _STOCK:
        return False
    if type(n) != int or n < 0:
        return False
    _STOCK[sku]["min"] = n
    return True


def set_price(sku, cents):
    if sku not in _STOCK:
        return False
    if type(cents) != int or cents < 0:
        return False
    _STOCK[sku]["price"] = cents
    return True


def get_price(sku):
    if sku not in _STOCK:
        return -1
    it = _STOCK[sku]
    if it["price"] is not None:
        return it["price"]
    # no fixed price: last cost plus markup, half up
    return (it["last_cost"] * (100 + _CFG["markup_pct"]) + 50) // 100


def adjust(sku, new_qty, reason="count"):
    """stock count correction. returns the difference, None if the call makes no sense,
       "ERR:reserved" if the new quantity is below what is reserved"""
    if sku not in _STOCK:
        return None
    if type(new_qty) != int or new_qty < 0:
        return None
    it = _STOCK[sku]
    if new_qty < it["res"]:
        return "ERR:reserved"
    tot = 0
    for l in it["lots"]:
        tot = tot + l[0]
    d = new_qty - tot
    if d == 0:
        return 0
    if d > 0:
        # found goods are booked at the last cost we paid
        it["lots"].append([d, it["last_cost"]])
    else:
        need = -d
        while need > 0:
            l = it["lots"][0]
            if l[0] <= need:
                need = need - l[0]
                it["lots"].pop(0)
            else:
                l[0] = l[0] - need
                need = 0
    _log("ADJ", sku, d, reason)
    return d


def stock_value(cat=None):
    v = 0
    for sku in _STOCK:
        it = _STOCK[sku]
        if cat is not None:
            if it["cat"] != cat:
                continue
        for l in it["lots"]:
            v = v + l[0] * l[1]
    return v


def history(sku=None):
    if sku is None:
        return list(_LOG)
    out = []
    for e in _LOG:
        if e[2] == sku:
            out.append(e)
    return out


# ---------------------------------------------------------------- reports

def low_stock():
    """[(sku, available, threshold)] for every item at or below its threshold, by sku"""
    out = []
    keys = list(_STOCK.keys())
    keys.sort()
    for sku in keys:
        it = _STOCK[sku]
        tot = 0
        for l in it["lots"]:
            tot = tot + l[0]
        av = tot - it["res"]
        m = it["min"]
        if m is None:
            m = _CFG["low"]
        if av <= m:
            out.append((sku, av, m))
    return out


def report():
    lines = []
    lines.append("%-10s %-20s %7s %8s %11s" % ("SKU", "NAME", "ON HAND", "RESERVED", "VALUE"))
    keys = list(_STOCK.keys())
    keys.sort()
    grand = 0
    for sku in keys:
        it = _STOCK[sku]
        tot = 0
        v = 0
        for l in it["lots"]:
            tot = tot + l[0]
            v = v + l[0] * l[1]
        grand = grand + v
        money = "%d.%02d" % (v // 100, v % 100)
        lines.append("%-10s %-20s %7d %8d %11s" % (sku, str(it["name"])[:20], tot, it["res"], money))
    money = "%d.%02d" % (grand // 100, grand % 100)
    lines.append("%-10s %-20s %7s %8s %11s" % ("TOTAL", "", "", "", money))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- pricing

def price_order(lines, tier="std", extras=[]):
    """price an order without touching the stock.
       lines = [(sku, qty), ...]   extras = [(label, cents), ...] surcharges
       returns a dict, or "ERR:empty", "ERR:tier", "ERR:unknown:<sku>", "ERR:qty:<sku>", "ERR:short:<sku>" """
    if not lines:
        return "ERR:empty"
    if tier not in TIER_DISC:
        return "ERR:tier"
    for ln in lines:
        sku = ln[0]
        q = ln[1]
        if sku not in _STOCK:
            return "ERR:unknown:%s" % sku
        if type(q) != int or q <= 0:
            return "ERR:qty:%s" % sku
        it = _STOCK[sku]
        tot = 0
        for l in it["lots"]:
            tot = tot + l[0]
        if tot - it["res"] < q:
            return "ERR:short:%s" % sku
    res_lines = []
    subtotal = 0
    disc_total = 0
    net_total = 0
    tax_total = 0
    qty_total = 0
    for ln in lines:
        sku = ln[0]
        q = ln[1]
        it = _STOCK[sku]
        if it["price"] is not None:
            unit = it["price"]
        else:
            unit = (it["last_cost"] * (100 + _CFG["markup_pct"]) + 50) // 100
        gross = unit * q
        pct = 0
        for t in _CFG["tiers"]:
            if q >= t[0]:
                pct = t[1]
        d = (gross * pct + 50) // 100
        net = gross - d
        # tax on the line after the quantity discount, but NOT reduced by the customer tier discount
        tax = (net * _CFG["tax"][it["cat"]] + 5000) // 10000
        res_lines.append({"sku": sku, "qty": q, "unit": unit, "gross": gross, "discount": d, "net": net, "tax": tax})
        subtotal = subtotal + gross
        disc_total = disc_total + d
        net_total = net_total + net
        tax_total = tax_total + tax
        qty_total = qty_total + q
    tdisc = (net_total * TIER_DISC[tier] + 50) // 100
    if tier == "staff":
        ship = 0
    elif net_total - tdisc >= _CFG["ship_free_over"]:
        ship = 0
    else:
        ship = _CFG["ship_flat"]
    if qty_total > HANDLING_OVER:
        extras.append(("handling", HANDLING_FEE))
    ex = 0
    for e in extras:
        ex = ex + e[1]
    total = subtotal - disc_total - tdisc + tax_total + ship + ex
    return {"lines": res_lines, "subtotal": subtotal, "discount": disc_total + tdisc, "tax": tax_total,
            "shipping": ship, "extras": extras, "total": total}


def place_order(lines, tier="std"):
    """price an order AND ship it. same result as price_order plus "cogs" and "margin".
       a sku may appear only once: "ERR:dup:<sku>" """
    # (copied from price_order because the stock must not change if anything is wrong)
    if not lines:
        return "ERR:empty"
    if tier not in TIER_DISC:
        return "ERR:tier"
    seen = []
    for ln in lines:
        sku = ln[0]
        q = ln[1]
        if sku in seen:
            return "ERR:dup:%s" % sku
        seen.append(sku)
        if sku not in _STOCK:
            return "ERR:unknown:%s" % sku
        if type(q) != int or q <= 0:
            return "ERR:qty:%s" % sku
        it = _STOCK[sku]
        tot = 0
        for l in it["lots"]:
            tot = tot + l[0]
        if tot - it["res"] < q:
            return "ERR:short:%s" % sku
    res_lines = []
    subtotal = 0
    disc_total = 0
    net_total = 0
    tax_total = 0
    qty_total = 0
    for ln in lines:
        sku = ln[0]
        q = ln[1]
        it = _STOCK[sku]
        if it["price"] is not None:
            unit = it["price"]
        else:
            unit = (it["last_cost"] * (100 + _CFG["markup_pct"]) + 50) // 100
        gross = unit * q
        pct = 0
        for t in _CFG["tiers"]:
            if q >= t[0]:
                pct = t[1]
        d = (gross * pct + 50) // 100
        net = gross - d
        tax = (net * _CFG["tax"][it["cat"]] + 5000) // 10000
        res_lines.append({"sku": sku, "qty": q, "unit": unit, "gross": gross, "discount": d, "net": net, "tax": tax})
        subtotal = subtotal + gross
        disc_total = disc_total + d
        net_total = net_total + net
        tax_total = tax_total + tax
        qty_total = qty_total + q
    tdisc = (net_total * TIER_DISC[tier] + 50) // 100
    if tier == "staff":
        ship = 0
    elif net_total - tdisc >= _CFG["ship_free_over"]:
        ship = 0
    else:
        ship = _CFG["ship_flat"]
    extras = []
    if qty_total > HANDLING_OVER:
        extras.append(("handling", HANDLING_FEE))
    ex = 0
    for e in extras:
        ex = ex + e[1]
    total = subtotal - disc_total - tdisc + tax_total + ship + ex
    # now take the goods out, oldest lot first
    cogs = 0
    for ln in lines:
        sku = ln[0]
        need = ln[1]
        it = _STOCK[sku]
        while need > 0:
            l = it["lots"][0]
            if l[0] <= need:
                cogs = cogs + l[0] * l[1]
                need = need - l[0]
                it["lots"].pop(0)
            else:
                cogs = cogs + need * l[1]
                l[0] = l[0] - need
                need = 0
        _log("OUT", sku, ln[1], "order")
    return {"lines": res_lines, "subtotal": subtotal, "discount": disc_total + tdisc, "tax": tax_total,
            "shipping": ship, "extras": extras, "total": total,
            "cogs": cogs, "margin": subtotal - disc_total - tdisc - cogs}


# ---------------------------------------------------------------- scanner commands

def do(cmd):
    """text commands from the handheld scanners:
         ADD sku name qty cost [cat]    -> "OK" | "ERR <code>" | "ERR parse"
         REM sku qty                    -> "OK <cost>" | "ERR:..."
         RES sku qty / REL sku qty      -> "OK" | "FAIL"
         QTY sku                        -> "<on hand> <available>" | "ERR:unknown"
         VAL [cat]                      -> "<value>"
         LOW                            -> "sku,sku,..." | "-"
       anything else: "ERR empty", "ERR verb", "ERR args" """
    p = cmd.split()
    if len(p) == 0:
        return "ERR empty"
    verb = p[0].upper()
    if verb == "ADD":
        if len(p) != 5 and len(p) != 6:
            return "ERR args"
        try:
            q = int(p[3])
            c = int(p[4])
        except ValueError:
            return "ERR parse"
        if len(p) == 6:
            r = add_item(p[1], p[2], q, c, p[5])
        else:
            r = add_item(p[1], p[2], q, c)
        if r == 0:
            return "OK"
        return "ERR %d" % r
    if verb == "REM":
        if len(p) != 3:
            return "ERR args"
        try:
            q = int(p[2])
        except ValueError:
            return "ERR parse"
        r = remove_item(p[1], q)
        if type(r) == str:
            return r
        return "OK %d" % r
    if verb == "RES":
        if len(p) != 3:
            return "ERR args"
        try:
            q = int(p[2])
        except ValueError:
            return "ERR parse"
        if reserve(p[1], q):
            return "OK"
        return "FAIL"
    if verb == "REL":
        if len(p) != 3:
            return "ERR args"
        try:
            q = int(p[2])
        except ValueError:
            return "ERR parse"
        if release(p[1], q):
            return "OK"
        return "FAIL"
    if verb == "QTY":
        if len(p) != 2:
            return "ERR args"
        if p[1] not in _STOCK:
            return "ERR:unknown"
        return "%d %d" % (on_hand(p[1]), available(p[1]))
    if verb == "VAL":
        if len(p) > 2:
            return "ERR args"
        if len(p) == 2:
            return "%d" % stock_value(p[1])
        return "%d" % stock_value()
    if verb == "LOW":
        if len(p) != 1:
            return "ERR args"
        names = []
        for row in low_stock():
            names.append(row[0])
        if len(names) == 0:
            return "-"
        return ",".join(names)
    return "ERR verb"
''',
            'test_inventory.py': r'''import unittest

import inventory as inv


class StockTests(unittest.TestCase):
    def setUp(self):
        inv.reset()

    def test_add_and_on_hand(self):
        self.assertEqual(inv.add_item("W-1", "Widget", 10, 250), 0)
        self.assertEqual(inv.add_item("W-1", "Widget again", 5, 300), 0)
        self.assertEqual(inv.on_hand("W-1"), 15)
        self.assertEqual(inv.available("W-1"), 15)
        self.assertEqual(inv.on_hand("nope"), -1)

    def test_add_error_codes(self):
        self.assertEqual(inv.add_item("", "x", 1, 1), -1)
        self.assertEqual(inv.add_item("has space", "x", 1, 1), -1)
        self.assertEqual(inv.add_item("W-1", "x", 0, 1), -2)
        self.assertEqual(inv.add_item("W-1", "x", 1, -1), -3)
        self.assertEqual(inv.add_item("W-1", "x", 1, 1, "toys"), -4)
        self.assertEqual(inv.add_item("W-1", "x", 1, 1, "food"), 0)
        self.assertEqual(inv.add_item("W-1", "x", 1, 1, "books"), -5)
        self.assertEqual(inv.history(), [(1, "IN", "W-1", 1, "lot@1")])

    def test_remove_is_fifo(self):
        inv.add_item("W-1", "Widget", 10, 250)
        inv.add_item("W-1", "Widget", 10, 300)
        self.assertEqual(inv.remove_item("W-1", 12), 10 * 250 + 2 * 300)
        self.assertEqual(inv.stock_value(), 8 * 300)
        self.assertEqual(inv.remove_item("W-1", 9), "ERR:short")
        self.assertEqual(inv.remove_item("W-1", 0), "ERR:qty")
        self.assertEqual(inv.remove_item("zzz", 1), "ERR:unknown")

    def test_reserve_blocks_shipping(self):
        inv.add_item("W-1", "Widget", 10, 250)
        self.assertTrue(inv.reserve("W-1", 7))
        self.assertFalse(inv.reserve("W-1", 4))
        self.assertEqual(inv.available("W-1"), 3)
        self.assertEqual(inv.remove_item("W-1", 4), "ERR:short")
        self.assertFalse(inv.release("W-1", 8))
        self.assertTrue(inv.release("W-1", 5))
        self.assertEqual(inv.remove_item("W-1", 4), 1000)

    def test_history(self):
        inv.add_item("A", "a", 3, 100)
        inv.add_item("B", "b", 4, 50, "food")
        inv.reserve("A", 1)
        inv.remove_item("B", 2)
        self.assertEqual(inv.history(), [(1, "IN", "A", 3, "lot@100"), (2, "IN", "B", 4, "lot@50"),
                                         (3, "RES", "A", 1, ""), (4, "OUT", "B", 2, "ship")])
        self.assertEqual(inv.history("B"), [(2, "IN", "B", 4, "lot@50"), (4, "OUT", "B", 2, "ship")])

    def test_adjust(self):
        inv.add_item("A", "a", 3, 100)
        inv.add_item("A", "a", 2, 120)
        self.assertEqual(inv.adjust("A", 8), 3)
        self.assertEqual(inv.stock_value(), 300 + 240 + 360)
        self.assertEqual(inv.adjust("A", 4, "damaged"), -4)
        self.assertEqual(inv.stock_value(), 120 + 360)
        self.assertIsNone(inv.adjust("B", 1))
        self.assertEqual(inv.history("A")[-1], (4, "ADJ", "A", -4, "damaged"))

    def test_value_by_category(self):
        inv.add_item("A", "a", 3, 100)
        inv.add_item("B", "b", 4, 50, "food")
        self.assertEqual(inv.stock_value(), 500)
        self.assertEqual(inv.stock_value("food"), 200)
        self.assertEqual(inv.stock_value("books"), 0)

    def test_low_stock(self):
        inv.add_item("A", "a", 3, 100)
        inv.add_item("B", "b", 40, 50, "food")
        inv.add_item("C", "c", 9, 50)
        inv.set_min("C", 10)
        self.assertEqual(inv.low_stock(), [("A", 3, 5), ("C", 9, 10)])
        inv.set_config("low", 2)
        self.assertEqual(inv.low_stock(), [("C", 9, 10)])

    def test_report(self):
        inv.add_item("B-2", "Bolt M8", 100, 12)
        inv.add_item("A-1", "A very long name for a small thing", 2, 19999)
        inv.reserve("B-2", 30)
        self.assertEqual(inv.report(),
                         "SKU        NAME                 ON HAND RESERVED       VALUE\n"
                         "A-1        A very long name for       2        0      399.98\n"
                         "B-2        Bolt M8                  100       30       12.00\n"
                         "TOTAL                                                 411.98\n")


class PricingTests(unittest.TestCase):
    def setUp(self):
        inv.reset()
        inv.add_item("W-1", "Widget", 200, 250)             # price 350
        inv.add_item("F-1", "Flour", 80, 99, "food")        # price 139
        inv.add_item("B-1", "Book", 20, 1000, "books")
        inv.set_price("B-1", 1299)

    def test_prices(self):
        self.assertEqual(inv.get_price("W-1"), 350)
        self.assertEqual(inv.get_price("F-1"), 139)
        self.assertEqual(inv.get_price("B-1"), 1299)
        inv.add_item("W-1", "Widget", 1, 333)
        self.assertEqual(inv.get_price("W-1"), 466)
        self.assertEqual(inv.get_price("?"), -1)

    def test_simple_order(self):
        q = inv.price_order([("W-1", 2), ("F-1", 3)])
        self.assertEqual(q["lines"][0], {"sku": "W-1", "qty": 2, "unit": 350, "gross": 700, "discount": 0,
                                         "net": 700, "tax": 140})
        self.assertEqual(q["lines"][1]["tax"], 29)
        self.assertEqual((q["subtotal"], q["discount"], q["tax"], q["shipping"], q["total"]),
                         (1117, 0, 169, 599, 1885))
        self.assertEqual(inv.on_hand("W-1"), 200)

    def test_bulk_and_tier_discount(self):
        q = inv.price_order([("W-1", 50), ("B-1", 10)], "gold")
        self.assertEqual([l["discount"] for l in q["lines"]], [1750, 650])
        self.assertEqual(q["subtotal"], 17500 + 12990)
        self.assertEqual(q["discount"], 1750 + 650 + 843)
        self.assertEqual(q["tax"], 3150)
        self.assertEqual(q["shipping"], 0)
        self.assertEqual(q["total"], 30490 - 3243 + 3150)

    def test_extras_and_staff(self):
        q = inv.price_order([("F-1", 5)], "staff", [("gift wrap", 150)])
        self.assertEqual(q["extras"], [("gift wrap", 150)])
        self.assertEqual((q["discount"], q["tax"], q["shipping"], q["total"]), (139, 49, 0, 695 - 139 + 49 + 150))

    def test_order_errors(self):
        self.assertEqual(inv.price_order([]), "ERR:empty")
        self.assertEqual(inv.price_order([("W-1", 1)], "platinum"), "ERR:tier")
        self.assertEqual(inv.price_order([("W-1", 1), ("X", 1)]), "ERR:unknown:X")
        self.assertEqual(inv.price_order([("W-1", 201)]), "ERR:short:W-1")
        self.assertEqual(inv.price_order([("W-1", 1.5)]), "ERR:qty:W-1")

    def test_place_order(self):
        inv.add_item("W-1", "Widget", 10, 300)
        r = inv.place_order([("W-1", 205), ("B-1", 1)])
        self.assertEqual(r["extras"], [("handling", 250)])
        self.assertEqual(r["cogs"], 200 * 250 + 5 * 300 + 1000)
        self.assertEqual(r["margin"], r["subtotal"] - r["discount"] - r["cogs"])
        self.assertEqual(inv.on_hand("W-1"), 5)
        self.assertEqual(inv.history()[-2:], [(5, "OUT", "W-1", 205, "order"), (6, "OUT", "B-1", 1, "order")])
        self.assertEqual(inv.place_order([("B-1", 1), ("B-1", 1)]), "ERR:dup:B-1")
        self.assertEqual(inv.on_hand("B-1"), 19)

    def test_config(self):
        self.assertTrue(inv.set_config("markup_pct", 100))
        self.assertEqual(inv.get_price("W-1"), 500)
        self.assertFalse(inv.set_config("markup_pct", -1))
        self.assertFalse(inv.set_config("colour", 1))
        self.assertIsNone(inv.get_config("colour"))
        self.assertTrue(inv.set_tax("toys", 1000))
        self.assertEqual(inv.add_item("T-1", "Top", 5, 100, "toys"), 0)
        self.assertTrue(inv.set_tiers([(2, 50)]))
        self.assertFalse(inv.set_tiers([(5, 10), (5, 20)]))
        q = inv.price_order([("T-1", 2)])
        self.assertEqual((q["discount"], q["tax"]), (200, 20))
        inv.reset()
        self.assertEqual(inv.get_config("markup_pct"), 40)
        self.assertEqual(inv.add_item("T-1", "Top", 5, 100, "toys"), -4)


class CommandTests(unittest.TestCase):
    def setUp(self):
        inv.reset()

    def test_commands(self):
        self.assertEqual(inv.do("ADD W-1 Widget 10 250"), "OK")
        self.assertEqual(inv.do("add F-1 Flour 3 99 food"), "OK")
        self.assertEqual(inv.do("ADD F-1 Flour 3 99"), "ERR -5")
        self.assertEqual(inv.do("ADD F-1 Flour x 99"), "ERR parse")
        self.assertEqual(inv.do("RES W-1 4"), "OK")
        self.assertEqual(inv.do("QTY W-1"), "10 6")
        self.assertEqual(inv.do("REM W-1 7"), "ERR:short")
        self.assertEqual(inv.do("REM W-1 6"), "OK 1500")
        self.assertEqual(inv.do("REL W-1 9"), "FAIL")
        self.assertEqual(inv.do("VAL"), "1297")
        self.assertEqual(inv.do("VAL food"), "297")
        self.assertEqual(inv.do("LOW"), "F-1,W-1")
        self.assertEqual(inv.do("  "), "ERR empty")
        self.assertEqual(inv.do("QTY"), "ERR args")
        self.assertEqual(inv.do("FLY W-1"), "ERR verb")


if __name__ == "__main__":
    unittest.main()
''',
        },
        "unchanged": ['test_inventory.py', 'REFACTOR.md'],
        "check": r'''import ast
import shutil
import tempfile

#EMBED LEGACY inventory.py
#EMBED VISIBLE_TESTS test_inventory.py

TMP = tempfile.mkdtemp(prefix="legacy-")
with open(os.path.join(TMP, "legacy_inventory.py"), "w") as f:
    f.write(LEGACY)
with open(os.path.join(TMP, "pristine_test_inventory.py"), "w") as f:
    f.write(VISIBLE_TESTS)
ENV = {**os.environ, "PYTHONPATH": os.getcwd(), "PYTHONDONTWRITEBYTECODE": "1"}


# ------------------------------------------------------------------ deterministic scenarios

class Rng:
    def __init__(self, seed):
        self.x = seed

    def n(self, k):
        self.x = (self.x * 1103515245 + 12345) % 2147483648
        return (self.x >> 8) % k

    def pick(self, seq):
        return seq[self.n(len(seq))]


SKUS = ["A1", "B2", "C3", "D4", "E5"]
CATS = ["general", "food", "books"]


def g_sku(r):
    if r.n(14) == 0:
        return r.pick(["", "bad sku", "ELEVENCHARS", "Z9", "tab\tsku"])
    return r.pick(SKUS)


def g_qty(r, top=120):
    if r.n(12) == 0:
        return r.pick([0, -3, 2.5, True, "7", None])
    return 1 + r.n(top)


def g_cat(r, sku):
    if r.n(12) == 0:
        return r.pick(CATS + ["toys", "lux"])
    return CATS[SKUS.index(sku) % 3] if sku in SKUS else "general"


def g_lines(r):
    lines = []
    for _ in range(1 + r.n(4)):
        lines.append([g_sku(r) if r.n(8) == 0 else r.pick(SKUS), g_qty(r, 150 if r.n(5) == 0 else 40)])
    return lines


def g_op(r, kind):
    if kind == "receive":
        sku = g_sku(r)
        cost = r.pick([-1, 1.5, None]) if r.n(15) == 0 else 1 + r.n(5000)
        return ["receive", sku, "Item " + str(sku), g_qty(r, 200), cost, g_cat(r, sku)]
    if kind in ("ship", "reserve", "release"):
        return [kind, g_sku(r), g_qty(r, 60)]
    if kind in ("on_hand", "available", "price_of"):
        return [kind, g_sku(r)]
    if kind == "set_min":
        return [kind, g_sku(r), r.pick([0, 3, 10, 50, 400, -1, 2.5])]
    if kind == "set_price":
        return [kind, g_sku(r), r.pick([0, 99, 1299, 45000, -5, "9", 7])]
    if kind == "adjust":
        return [kind, g_sku(r), r.pick([0, 1, 5, 40, 90, 300, -1, 1.5]), r.pick(["count", "damaged", "found"])]
    if kind == "value":
        return [kind, r.pick([None, None, "general", "food", "books", "toys"])]
    if kind == "history":
        return [kind, r.pick([None, "A1", "C3", "Z9"])]
    if kind in ("low_stock", "report"):
        return [kind]
    if kind == "quote":
        extras = [] if r.n(3) else [["wrap", 150]] if r.n(2) else [["rush", 900], ["gift card", 75]]
        return [kind, g_lines(r), r.pick(["std", "std", "gold", "staff", "vip"]) if r.n(9) else "std", extras]
    if kind == "place":
        return [kind, g_lines(r), r.pick(["std", "gold", "staff", "std", "none"])]
    if kind == "cfg":
        key = r.pick(["low", "markup_pct", "ship_flat", "ship_free_over"])
        val = {"low": [0, 3, 25, 60], "markup_pct": [0, 15, 33, 100], "ship_flat": [0, 450, 1999],
               "ship_free_over": [0, 2500, 99999]}[key]
        return [kind, key, r.pick(val)]
    if kind == "set_tax":
        return [kind, r.pick(CATS + ["toys", "lux", ""]), r.pick([0, 500, 1250, 2500, 10000, 10001, -1, 7.5])]
    if kind == "set_tiers":
        return [kind, r.pick([[], [[2, 50]], [[5, 3], [20, 12], [60, 33]], [[5, 10], [5, 20]], [[0, 5]],
                              [[3, 101]], [[10, 5], [50, 10], [100, 15]], [[4, 7, 1]], 5, [[8, 2.5]]])]
    if kind == "cmd":
        sku = r.pick(SKUS + ["Z9"])
        return [kind, r.pick([
            "ADD %s Name%d %d %d" % (sku, r.n(9), 1 + r.n(90), 1 + r.n(900)),
            "add %s Thing %d %d %s" % (sku, 1 + r.n(90), 1 + r.n(900), r.pick(CATS + ["toys"])),
            "REM %s %d" % (sku, r.n(50)), "rem %s %d" % (sku, 1 + r.n(20)),
            "RES %s %d" % (sku, r.n(30)), "REL %s %d" % (sku, r.n(30)),
            "QTY %s" % sku, "VAL", "VAL %s" % r.pick(CATS + ["toys"]), "LOW", "low",
            "", "   ", "FLY %s" % sku, "ADD %s" % sku, "REM %s x" % sku, "ADD %s N 1 one" % sku,
            "QTY", "LOW now", "VAL a b", "RES %s" % sku, "ADD %s N -4 10" % sku, "ADD toolongsku1 N 4 10",
        ])]
    raise ValueError(kind)


FOCUS = {
    "stock": ["receive"] * 8 + ["ship"] * 6 + ["reserve"] * 3 + ["release"] * 3 + ["adjust"] * 3
             + ["on_hand", "available", "value", "history", "low_stock", "report", "set_min"],
    "orders": ["receive"] * 5 + ["quote"] * 9 + ["place"] * 4 + ["set_price"] * 3 + ["price_of"] * 2
              + ["reserve", "release", "history", "value"],
    "config": ["receive"] * 5 + ["quote"] * 6 + ["cfg"] * 4 + ["set_tax"] * 3 + ["set_tiers"] * 3
              + ["price_of"] * 2 + ["low_stock"] * 2 + ["place", "set_min"],
    "commands": ["cmd"] * 12 + ["receive"] * 2 + ["report", "history", "low_stock", "reserve"],
    "mixed": ["receive"] * 6 + ["ship", "ship", "reserve", "release", "adjust", "adjust", "on_hand", "available",
                                "price_of", "set_min", "set_price", "value", "history", "low_stock", "report",
                                "quote", "quote", "quote", "place", "place", "cfg", "set_tax", "set_tiers",
                                "cmd", "cmd", "cmd"],
}


def scenario(seed, focus, n):
    r = Rng(seed)
    ops = [["receive", s, "Item " + s, 20 + r.n(180), 50 + r.n(3000), CATS[i % 3]] for i, s in enumerate(SKUS[:4])]
    while len(ops) < n:
        ops.append(g_op(r, r.pick(FOCUS[focus])))
    ops += [["report"], ["history", None], ["low_stock"], ["value", None]]
    return ops


# ------------------------------------------------------------------ drivers (run in a subprocess)

API_DRIVER = r"""
import json, sys
sys.path.insert(1, sys.argv[1])
import legacy_inventory as L
import stockroom as S

ops = json.loads(sys.argv[2])
wh = S.Warehouse()
L.reset()
CFG_ATTR = {"low": (lambda: wh, "low_stock_default"), "markup_pct": (lambda: wh.policy, "markup_pct"),
            "ship_flat": (lambda: wh.policy, "shipping_flat"), "ship_free_over": (lambda: wh.policy, "free_shipping_over")}
ADD = {-1: "InvalidSku", -2: "InvalidQuantity", -3: "InvalidCost", -4: "UnknownCategory", -5: "CategoryMismatch"}
ERR = {"unknown": "UnknownSku", "qty": "InvalidQuantity", "short": "InsufficientStock", "dup": "DuplicateLine",
       "empty": "EmptyOrder", "tier": "InvalidTier", "reserved": "InsufficientStock"}


def ok(v):
    return {"ok": json.loads(json.dumps(v))}


def err(name, sku="-"):
    return {"err": name, "sku": sku}


def bad_pos(q):
    return type(q) is not int or q <= 0


def legacy(op, a):
    unknown = len(a) > 0 and isinstance(a[0], str) and L.on_hand(a[0]) == -1
    if op == "receive":
        r = L.add_item(*a)
        return ok(None) if r == 0 else err(ADD[r])
    if op == "ship":
        r = L.remove_item(*a)
        return err(ERR[r[4:]]) if isinstance(r, str) else ok(r)
    if op in ("reserve", "release"):
        r = getattr(L, op)(*a)
        return ok(None) if r else err("UnknownSku" if unknown else "InvalidQuantity" if bad_pos(a[1]) else "InsufficientStock")
    if op in ("on_hand", "available", "price_of"):
        r = {"on_hand": L.on_hand, "available": L.available, "price_of": L.get_price}[op](*a)
        return err("UnknownSku") if unknown else ok(r)
    if op in ("set_min", "set_price"):
        r = getattr(L, op)(*a)
        return ok(None) if r else err("UnknownSku" if unknown else "InvalidQuantity" if op == "set_min" else "InvalidCost")
    if op == "adjust":
        r = L.adjust(*a)
        if r is None:
            return err("UnknownSku" if unknown else "InvalidQuantity")
        return err("InsufficientStock") if r == "ERR:reserved" else ok(r)
    if op == "value":
        return ok(L.stock_value(*a))
    if op == "history":
        return ok(L.history(*a))
    if op == "low_stock":
        return ok(L.low_stock())
    if op == "report":
        return ok(L.report())
    if op in ("quote", "place"):
        r = L.price_order(a[0], a[1], [tuple(e) for e in a[2]]) if op == "quote" else L.place_order(*a)
        if isinstance(r, str):
            parts = r.split(":", 2)
            return err(ERR[parts[1]], parts[2] if len(parts) == 3 else "-")
        return ok(r)
    if op == "cmd":
        return ok(L.do(*a))
    if op == "cfg":
        assert L.set_config(*a)
        return ok(None)
    if op == "set_tax":
        return ok(None) if L.set_tax(*a) else err("InvalidConfig")
    if op == "set_tiers":
        return ok(None) if L.set_tiers(*a) else err("InvalidConfig")
    raise ValueError(op)


def new(op, a):
    try:
        if op == "place":
            return ok(wh.place_order(*a))
        if op == "low_stock":
            return ok(S.low_stock(wh))
        if op == "report":
            return ok(S.stock_report(wh))
        if op == "cmd":
            return ok(S.run_command(wh, *a))
        if op == "cfg":
            holder, attr = CFG_ATTR[a[0]]
            setattr(holder(), attr, a[1])
            return ok(None)
        if op == "set_tax":
            return ok(wh.policy.set_tax(*a))
        if op == "set_tiers":
            return ok(wh.policy.set_bulk_tiers(*a))
        return ok(getattr(wh, op)(*a))
    except S.StockroomError as e:
        return err(type(e).__name__, e.sku if op in ("quote", "place") and type(e).__name__ not in ("EmptyOrder", "InvalidTier") else "-")


mismatch = None
for i, (op, *a) in enumerate(ops):
    want = legacy(op, json.loads(json.dumps(a)))
    try:
        got = new(op, a)
    except Exception as e:
        got = {"raised": type(e).__name__ + ": " + str(e)[:80]}
    if json.dumps(want, sort_keys=True) != json.dumps(got, sort_keys=True):
        mismatch = "op %d %s%s: legacy %s, stockroom %s" % (i, op, json.dumps(a)[:70], json.dumps(want)[:90], json.dumps(got)[:90])
        break
print(json.dumps(mismatch))
"""

FACADE_DRIVER = r"""
import json, sys
sys.path.insert(1, sys.argv[1])
import legacy_inventory as L
import inventory as F

NAMES = {"receive": "add_item", "ship": "remove_item", "price_of": "get_price", "value": "stock_value",
         "quote": "price_order", "place": "place_order", "cmd": "do", "cfg": "set_config"}
ops = json.loads(sys.argv[2])
L.reset()
F.reset()
mismatch = None
for i, (op, *a) in enumerate(ops):
    name = NAMES.get(op, op)
    want = getattr(L, name)(*json.loads(json.dumps(a)))
    try:
        got = getattr(F, name)(*a)
        got_s = json.dumps(got, sort_keys=True)
    except Exception as e:
        got_s = json.dumps({"raised": type(e).__name__ + ": " + str(e)[:80]})
    if json.dumps(want, sort_keys=True) != got_s:
        mismatch = "op %d %s%s: legacy %s, facade %s" % (i, name, json.dumps(a)[:70], json.dumps(want)[:90], got_s[:90])
        break
if mismatch is None:
    for key in ("low", "markup_pct", "ship_flat", "ship_free_over", "nope"):
        if L.get_config(key) != F.get_config(key):
            mismatch = "get_config(%r): legacy %r, facade %r" % (key, L.get_config(key), F.get_config(key))
    L.reset(); F.reset()
    if L.report() != F.report() or F.history() != [] or F.get_config("markup_pct") != 40 or F.add_item("T", "t", 1, 1, "toys") != -4:
        mismatch = "reset() does not give a fresh default warehouse"
print(json.dumps(mismatch))
"""


def differential(driver, ops):
    got = py_json(driver, timeout=20, env=ENV, args=(TMP, json.dumps(ops)))
    assert got is None, got


def boundaries():
    """thresholds and rounding halves: bulk tiers, handling surcharge, free shipping after the tier discount"""
    ops = [["receive", "A1", "Item A1", 1000, 100, "general"], ["set_price", "A1", 5],
           ["receive", "B2", "Item B2", 1000, 100, "food"], ["set_price", "B2", 33],
           ["receive", "C3", "Item C3", 1000, 70, "books"], ["receive", "D4", "Item D4", 300, 25, "general"]]
    for q in (9, 10, 49, 50, 99, 100, 101, 110):
        for tier in ("std", "gold", "staff"):
            ops.append(["quote", [["A1", q]], tier, []])
            ops.append(["quote", [["B2", q], ["D4", 3]], tier, [["wrap", 10]]])
    ops += [["quote", [["A1", 99], ["B2", 1]], "std", []], ["quote", [["A1", 100], ["B2", 1]], "std", []],
            ["quote", [["A1", 50], ["A1", 51]], "gold", []], ["place", [["A1", 60], ["D4", 41]], "gold"],
            ["place", [["A1", 60], ["D4", 40]], "staff"]]
    for over in (902, 903, 904, 930, 931, 932):
        ops += [["cfg", "ship_free_over", over], ["quote", [["C3", 10]], "gold", []], ["quote", [["C3", 10]], "std", []],
                ["quote", [["C3", 10]], "staff", []]]
    for markup in (0, 33, 37, 101):
        ops += [["cfg", "markup_pct", markup], ["price_of", "C3"], ["price_of", "D4"], ["quote", [["D4", 7], ["C3", 13]], "gold", []]]
    ops += [["set_tax", "food", 1250], ["set_tax", "general", 50], ["set_tiers", [[7, 1], [13, 99], [14, 100]]]]
    for q in (6, 7, 12, 13, 14):
        ops.append(["quote", [["B2", q], ["D4", q], ["C3", q]], "gold", []])
    return ops


def snippet(code):
    """Run assertions against the agent's code; any failure (or hang) fails the case."""
    rc, out, err = run_py("from stockroom import *\nimport stockroom\n" + code, timeout=15, env=ENV)
    assert rc == 0, (err.strip().splitlines() or ["exit %d" % rc])[-1][:200]


# ------------------------------------------------------------------ structure

MUTABLE_CALLS = {"list", "dict", "set", "defaultdict", "OrderedDict", "deque", "Counter", "bytearray"}


def module_state(path):
    """names assigned at module level to a mutable container"""
    tree = ast.parse(open(path).read())
    bad = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            v = node.value
            mutable = isinstance(v, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)) or (
                isinstance(v, ast.Call) and (getattr(v.func, "id", None) in MUTABLE_CALLS
                                             or getattr(v.func, "attr", None) in MUTABLE_CALLS))
            if mutable and names != ["__all__"]:
                bad.append("%s:%d" % (path, node.lineno))
    return tree, bad


def package_files():
    assert os.path.isdir("stockroom"), "no stockroom package"
    return sorted(os.path.join(d, n) for d, _, names in os.walk("stockroom") for n in names if n.endswith(".py"))


def t_layout():
    for name in ("__init__", "errors", "pricing", "warehouse", "reports", "commands"):
        assert os.path.isfile("stockroom/%s.py" % name), "stockroom/%s.py is missing" % name
    snippet("""
import stockroom.errors, stockroom.pricing, stockroom.warehouse, stockroom.reports, stockroom.commands
assert stockroom.warehouse.Warehouse is Warehouse and stockroom.warehouse.Movement is stockroom.Movement
assert stockroom.pricing.PricingPolicy is stockroom.PricingPolicy
assert stockroom.reports.low_stock is stockroom.low_stock and stockroom.reports.stock_report is stockroom.stock_report
assert stockroom.commands.run_command is stockroom.run_command
for n in ("StockroomError InvalidSku InvalidQuantity InvalidCost UnknownCategory CategoryMismatch UnknownSku "
          "InsufficientStock InvalidTier EmptyOrder DuplicateLine InvalidConfig").split():
    assert getattr(stockroom.errors, n) is getattr(stockroom, n), n
""")


def t_no_module_state():
    bad = []
    for path in package_files():
        tree, b = module_state(path)
        bad += b
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Global), "global statement in " + path
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(m.split(".")[0] == "inventory" for m in mods), path + " imports inventory"
    assert not bad, "mutable module-level state: " + ", ".join(bad[:4])


def t_facade_thin():
    src = open("inventory.py").read()
    assert len(src.splitlines()) <= 150, "inventory.py has %d lines" % len(src.splitlines())
    tree, bad = module_state("inventory.py")
    assert not bad, "mutable module-level state: " + ", ".join(bad)
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert any((isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "stockroom")
               or (isinstance(n, ast.Import) and any(a.name.split(".")[0] == "stockroom" for a in n.names))
               for n in imports), "inventory.py does not import stockroom"
    package_files()


def t_visible():
    rc, out, err = sh([sys.executable, os.path.join(TMP, "pristine_test_inventory.py")], timeout=30, env=ENV)
    assert rc == 0 and "Ran 17 tests" in err, err.strip()[-200:]


case("visible_tests", t_visible)
case("layout", t_layout)
case("no_module_state", t_no_module_state)
case("facade_thin", t_facade_thin)

case("exception_hierarchy", snippet, """
table = {InvalidSku: ValueError, InvalidQuantity: ValueError, InvalidCost: ValueError, UnknownCategory: KeyError,
         UnknownSku: KeyError, InvalidTier: ValueError, EmptyOrder: ValueError, InvalidConfig: ValueError,
         CategoryMismatch: None, InsufficientStock: None, DuplicateLine: None}
for cls, base in table.items():
    assert issubclass(cls, StockroomError) and cls is not StockroomError, cls
    assert issubclass(cls, ValueError) == (base is ValueError), cls
    assert issubclass(cls, KeyError) == (base is KeyError), cls
assert issubclass(StockroomError, Exception) and not issubclass(StockroomError, (ValueError, KeyError))
assert len(set(table)) == 11
""")

for k, (seed, focus, n) in enumerate([(11, "stock", 140), (12, "stock", 140), (21, "orders", 140), (22, "orders", 140),
                                      (31, "config", 150), (32, "config", 150), (41, "commands", 150),
                                      (51, "mixed", 220), (52, "mixed", 220), (53, "mixed", 220)]):
    case("api_matches_legacy_%s_%d" % (focus, seed), differential, API_DRIVER, scenario(seed, focus, n))
case("api_matches_legacy_boundaries", differential, API_DRIVER, boundaries())

for seed, focus, n in [(61, "stock", 120), (62, "orders", 120), (63, "commands", 120), (64, "mixed", 200)]:
    case("facade_matches_legacy_%s" % focus, differential, FACADE_DRIVER, scenario(seed, focus, n))
case("facade_matches_legacy_boundaries", differential, FACADE_DRIVER, boundaries())

case("two_warehouses_independent", snippet, """
a, b = Warehouse(), Warehouse()
a.receive("X", "x", 5, 100)
assert b.history() == [] and b.value() == 0 and low_stock(b) == []
try:
    b.on_hand("X")
    raise SystemExit("the second warehouse sees the item of the first")
except UnknownSku:
    pass
b.receive("X", "other", 7, 300, "food")
b.reserve("X", 2)
assert (a.on_hand("X"), a.available("X"), b.on_hand("X"), b.available("X")) == (5, 5, 7, 5)
assert [m.seq for m in a.history()] == [1] and [m.seq for m in b.history()] == [1, 2]
a.policy.markup_pct = 100
a.low_stock_default = 1
assert (a.price_of("X"), b.price_of("X")) == (200, 420)
assert low_stock(a) == [] and low_stock(b) == [("X", 5, 5)]
assert a.policy is not b.policy
shared = PricingPolicy(markup_pct=0)
c, d = Warehouse(shared), Warehouse(policy=shared, low_stock_default=9)
assert c.policy is shared and d.policy is shared and d.low_stock_default == 9 and c.low_stock_default == 5
""")

case("policies_independent", snippet, """
p, q = PricingPolicy(), PricingPolicy()
p.set_tax("toys", 500)
p.tax_bp["food"] = 0
p.set_bulk_tiers([(2, 50)])
assert "toys" not in q.tax_bp and q.tax_bp == {"general": 2000, "food": 700, "books": 0}
assert q.bulk_tiers == ((10, 5), (50, 10), (100, 15)) and q.bulk_discount_pct(10) == 5 and p.bulk_discount_pct(10) == 50
src = {"general": 100}
r = PricingPolicy(tax_bp=src)
src["x"] = 1
r.set_tax("y", 5)
assert "x" not in r.tax_bp and "y" not in src
tiers = [[5, 10]]
r2 = PricingPolicy(bulk_tiers=tiers)
tiers.append([9, 20])
assert r2.bulk_tiers == ((5, 10),) and r2.bulk_discount_pct(9) == 10
w1 = Warehouse()
w1.policy.set_tax("toys", 1)
w1.receive("T", "t", 1, 1, "toys")
try:
    Warehouse().receive("T", "t", 1, 1, "toys")
    raise SystemExit("a category added to one warehouse's policy is valid in a new warehouse")
except UnknownCategory:
    pass
assert PricingPolicy().tax_bp == {"general": 2000, "food": 700, "books": 0}
""")

case("quote_has_no_shared_default", snippet, """
w = Warehouse()
w.receive("X", "x", 500, 100)
q1 = w.quote([("X", 150)])
q2 = w.quote([("X", 150)])
assert q1 == q2 and list(map(tuple, q1["extras"])) == [("handling", 250)], q2["extras"]
mine = [("wrap", 100)]
q3 = w.quote([("X", 150)], "std", mine)
assert mine == [("wrap", 100)], "the caller's extras were modified"
assert q3["extras"] == [("wrap", 100), ("handling", 250)] and q3["extras"] is not mine
assert q3["total"] == q1["total"] + 100
assert w.quote([("X", 1)])["extras"] == [] and w.quote([("X", 1)], extras=(("a", 1),))["extras"] == [("a", 1)]
assert w.place_order([("X", 150)])["extras"] == [("handling", 250)] and w.place_order([("X", 2)])["extras"] == []
""")

case("facade_has_no_shared_default", snippet, """
import inventory as inv
inv.reset()
inv.add_item("X", "x", 500, 100)
a = inv.price_order([("X", 150)])
b = inv.price_order([("X", 150)])
assert a["total"] == b["total"] and len(b["extras"]) == 1, b
assert list(inv.price_order([("X", 1)])["extras"]) == []
inv.reset()
inv.add_item("X", "x", 500, 100)
assert list(inv.price_order([("X", 1)])["extras"]) == []
assert inv.history() == [(1, "IN", "X", 500, "lot@100")] and type(inv.history()[0]) is tuple
""")

case("errors_receive", snippet, """
w = Warehouse()
def raises(exc, *a):
    try:
        w.receive(*a)
    except StockroomError as e:
        assert type(e) is exc, (a, type(e).__name__)
        return
    raise SystemExit("no exception for %r" % (a,))
raises(InvalidSku, "", "n", 1, 1)
raises(InvalidSku, 12, "n", 1, 1)
raises(InvalidSku, "a b", "n", 0, -1, "nope")
raises(InvalidSku, "ABCDEFGHIJK", "n", 1, 1)
raises(InvalidQuantity, "ABCDEFGHIJ", "n", 0, -1, "nope")
raises(InvalidQuantity, "A", "n", True, 1)
raises(InvalidQuantity, "A", "n", 2.0, 1)
raises(InvalidCost, "A", "n", 1, -1, "nope")
raises(InvalidCost, "A", "n", 1, 1.5)
raises(UnknownCategory, "A", "n", 1, 1, "nope")
assert w.history() == [] and w.value() == 0
w.receive("A", "first", 1, 1, "food")
raises(CategoryMismatch, "A", "n", 1, 1)
raises(CategoryMismatch, "A", "n", 1, 1, "books")
raises(UnknownCategory, "A", "n", 1, 1, "nope")
w.receive("A", "second", 2, 0, "food")
assert stock_report(w).splitlines()[1].split()[:2] == ["A", "first"] and len(w.history()) == 2
""")

case("errors_stock", snippet, """
w = Warehouse()
w.receive("A", "a", 10, 100)
def raises(exc, fn, *a):
    try:
        fn(*a)
    except StockroomError as e:
        assert type(e) is exc, (fn.__name__, a, type(e).__name__)
        return e
    raise SystemExit("no exception for %s%r" % (fn.__name__, a))
for fn in (w.ship, w.reserve, w.release):
    assert raises(UnknownSku, fn, "N", 0).sku == "N"
    assert raises(InvalidQuantity, fn, "A", 0).sku == "A"
    raises(InvalidQuantity, fn, "A", True)
assert raises(InsufficientStock, w.ship, "A", 11).sku == "A"
assert raises(InsufficientStock, w.reserve, "A", 11).sku == "A"
assert raises(InsufficientStock, w.release, "A", 1).sku == "A"
for fn, a in ((w.on_hand, ("N",)), (w.available, ("N",)), (w.price_of, ("N",)), (w.set_min, ("N", -1)),
              (w.set_price, ("N", -1)), (w.adjust, ("N", -1))):
    raises(UnknownSku, fn, *a)
raises(InvalidQuantity, w.set_min, "A", -1)
raises(InvalidCost, w.set_price, "A", -1)
raises(InvalidCost, w.set_price, "A", 9.99)
raises(InvalidQuantity, w.adjust, "A", -1)
w.reserve("A", 4)
raises(InsufficientStock, w.adjust, "A", 3)
raises(InsufficientStock, w.ship, "A", 7)
assert w.adjust("A", 10) == 0
assert [tuple(m) for m in w.history()] == [(1, "IN", "A", 10, "lot@100"), (2, "RES", "A", 4, "")]
try:
    w.on_hand("N")
except KeyError:
    pass
""")

case("errors_orders", snippet, """
w = Warehouse()
w.receive("A", "a", 10, 100)
w.receive("B", "b", 10, 100)
def raises(exc, fn, *a):
    try:
        fn(*a)
    except StockroomError as e:
        assert type(e) is exc, (fn.__name__, a, type(e).__name__)
        return e
    raise SystemExit("no exception for %s%r" % (fn.__name__, a))
for fn in (w.quote, w.place_order):
    raises(EmptyOrder, fn, [])
    raises(EmptyOrder, fn, (), "bogus")
    raises(InvalidTier, fn, [("N", 0)], "bogus")
    assert raises(UnknownSku, fn, [("A", 1), ("N", 0)]).sku == "N"
    assert raises(InvalidQuantity, fn, [("A", 1), ("B", 0), ("N", 1)]).sku == "B"
    assert raises(InsufficientStock, fn, [("A", 1), ("B", 11)]).sku == "B"
assert raises(DuplicateLine, w.place_order, [("A", 1), ("B", 1), ("A", 99)]).sku == "A"
assert raises(DuplicateLine, w.place_order, [("B", 1), ("B", 0)]).sku == "B"
assert raises(UnknownSku, w.place_order, [("N", 1), ("N", 1)]).sku == "N"
q = w.quote([("A", 6), ("A", 6)])
assert q["subtotal"] == 2 * 6 * 140 and len(q["lines"]) == 2
assert len(w.history()) == 2 and w.on_hand("A") == 10 and w.on_hand("B") == 10
""")

case("movement_log", snippet, """
w = Warehouse()
w.receive("A", "a", 3, 100)
w.receive("B", "b", 4, 50, "food")
w.reserve("A", 1)
w.place_order([("B", 2)])
w.adjust("A", 5, "found")
h = w.history()
assert h == [(1, "IN", "A", 3, "lot@100"), (2, "IN", "B", 4, "lot@50"), (3, "RES", "A", 1, ""),
             (4, "OUT", "B", 2, "order"), (5, "ADJ", "A", 2, "found")], h
m = h[4]
assert isinstance(m, Movement) and isinstance(m, tuple)
assert (m.seq, m.kind, m.sku, m.qty, m.note) == (5, "ADJ", "A", 2, "found") and Movement._fields == ("seq", "kind", "sku", "qty", "note")
assert w.history("B") == [h[1], h[3]] and w.history("zzz") == []
h.clear()
assert len(w.history()) == 5
assert w.value() == 3 * 100 + 2 * 100 + 2 * 50
""")

case("run_command", snippet, """
w = Warehouse()
talk = [("ADD N-7 Nut 40 9", "OK"), ("add S-1 Salt 6 45 food", "OK"), ("ADD S-1 Salt 6 45", "ERR -5"),
        ("ADD S-1 Salt 0 45 food", "ERR -2"), ("ADD S-1 Salt 6 4.5 food", "ERR parse"), ("ADD S-1 Salt 6", "ERR args"),
        ("ADD X-1 Thing 1 1 toys", "ERR -4"), ("res N-7 15", "OK"), ("RES N-7 26", "FAIL"), ("QTY N-7", "40 25"),
        ("REM N-7 26", "ERR:short"), ("REM N-7 0", "ERR:qty"), ("REM nope 1", "ERR:unknown"), ("REM N-7 25", "OK 225"),
        ("REL N-7 16", "FAIL"), ("REL N-7 15", "OK"), ("QTY nope", "ERR:unknown"), ("VAL", "405"), ("VAL food", "270"),
        ("VAL nope", "0"), ("LOW", "-"), ("REM S-1 1", "OK 45"), ("LOW", "S-1"), ("", "ERR empty"), ("LOW x", "ERR args"),
        ("JUMP", "ERR verb"), ("RES N-7 many", "ERR parse"), ("QTY N-7 1", "ERR args")]
for text, want in talk:
    got = run_command(w, text)
    assert got == want, (text, got, want)
assert w.on_hand("N-7") == 15 and len(w.history()) == 6
""")

case("custom_policy", snippet, """
p = PricingPolicy(tax_bp={"general": 1000, "lux": 2500}, bulk_tiers=[(3, 10)], markup_pct=100, shipping_flat=100,
                  free_shipping_over=5000)
assert (p.markup_pct, p.shipping_flat, p.free_shipping_over) == (100, 100, 5000)
assert [p.bulk_discount_pct(n) for n in (1, 2, 3, 500)] == [0, 0, 10, 10]
assert p.default_price(150) == 300 and PricingPolicy().default_price(333) == 466
assert p.tax("lux", 1080) == 270 and PricingPolicy().tax("food", 417) == 29
assert (p.shipping("std", 4999), p.shipping("gold", 5000), p.shipping("staff", 1)) == (100, 0, 0)
w = Warehouse(p)
w.receive("R", "Ring", 9, 150, "lux")
try:
    w.receive("F", "Flour", 9, 150, "food")
    raise SystemExit("food is not a category of this policy")
except UnknownCategory:
    pass
q = w.quote([("R", 4)], "gold")
assert q["lines"] == [{"sku": "R", "qty": 4, "unit": 300, "gross": 1200, "discount": 120, "net": 1080, "tax": 270}], q
assert (q["subtotal"], q["discount"], q["tax"], q["shipping"], q["total"]) == (1200, 152, 270, 100, 1418), q
p.free_shipping_over = 1048
assert w.quote([("R", 4)], "gold")["shipping"] == 0
p.free_shipping_over = 1049
assert w.quote([("R", 4)], "gold")["shipping"] == 100 and w.quote([("R", 4)], "staff")["shipping"] == 0
for bad in (dict(markup_pct=-1), dict(shipping_flat=1.5), dict(free_shipping_over=True), dict(tax_bp={"a": 10001}),
            dict(tax_bp={"": 5}), dict(bulk_tiers=[(5, 1), (5, 2)]), dict(bulk_tiers=[(0, 1)]), dict(bulk_tiers=[(2, 101)])):
    try:
        PricingPolicy(**bad)
        raise SystemExit("no InvalidConfig for %r" % (bad,))
    except InvalidConfig:
        pass
for fn, a in ((p.set_tax, ("", 1)), (p.set_tax, ("x", -1)), (p.set_bulk_tiers, ([(3, 1), (2, 1)],)), (p.set_bulk_tiers, (7,))):
    try:
        fn(*a)
        raise SystemExit("no InvalidConfig for %r" % (a,))
    except InvalidConfig:
        pass
assert p.bulk_tiers == ((3, 10),) and p.tax_bp == {"general": 1000, "lux": 2500}
p.set_bulk_tiers([])
assert p.bulk_tiers == () and p.bulk_discount_pct(1000) == 0
""")

case("reports", snippet, """
w = Warehouse(low_stock_default=12)
assert stock_report(w) == ("SKU        NAME                 ON HAND RESERVED       VALUE\\n"
                           "TOTAL                                                   0.00\\n")
w.receive("Q-2", "Quill pen, goose feather, black", 12, 1234)
w.receive("C-1", 42, 3000, 7, "books")
w.receive("Q-2", "ignored", 1, 5)
w.reserve("C-1", 2990)
w.set_min("Q-2", 13)
assert stock_report(w) == ("SKU        NAME                 ON HAND RESERVED       VALUE\\n"
                           "C-1        42                      3000     2990      210.00\\n"
                           "Q-2        Quill pen, goose fea      13        0      148.13\\n"
                           "TOTAL                                                 358.13\\n"), stock_report(w)
assert low_stock(w) == [("C-1", 10, 12), ("Q-2", 13, 13)], low_stock(w)
w.low_stock_default = 9
w.set_min("Q-2", 12)
assert low_stock(w) == []
""")

shutil.rmtree(TMP, ignore_errors=True)
finish()
''',
    },
    # ==================== stale_report ====================
    {
        "id": 'stale_report',
        "prompt": ('This project renders paginated sales reports as text (package reportgen/). One test fails: run '
                   'python3 -m unittest discover -s tests. Find the real cause and fix it in the package. README.md '
                   'is the specification, and the failing test may not be the only place where the code disagrees '
                   'with it: the grading runs further tests of the caching contract and of the pagination contract '
                   'described there, so check both against the README. Caching has to stay effective (identical '
                   "requests must still be served without calling the source's fetch() again). Do not change "
                   'tests/test_report.py or README.md.'),
        "files": {
            'README.md': r'''# reportgen

Paginated sales summaries as plain text. This file is the specification: where the code and
this file disagree, the code is wrong.

```python
from reportgen import build_report, ListSource

source = ListSource("sales", records)
print(build_report(source, group_by="region", currency="EUR", page=1))
```

## Sources and records

A source is any object with a `name` (text) and a `fetch()` method that returns a list of
records. A record is a dict with the text fields `region`, `product` and `channel` and the
integer `amount_cents` (US dollar cents; negative for a refund). `fetch()` may be slow (a file,
a database), which is why rendered pages are cached. A source is identified by its `name`:
two source objects with the same name are taken to hold the same data.

## build_report

```
build_report(source, group_by="region", currency=None, sort="name", descending=False,
             page=1, page_size=None, cache=None, config=None) -> str
```

- `group_by`: `region`, `product` or `channel`. One group per distinct value.
- `currency`: a code that has an exchange rate in the configuration; `None` means the
  configured default (`USD`). Codes are case-insensitive and are shown in upper case.
- `sort`: `name`, `orders` (number of records in the group) or `total`. Groups that tie stay in
  ascending name order, also when `descending` is true.
- `page`, `page_size`: see Pagination. `page_size=None` means the configured default (10).
- `cache`: a `ReportCache`; `None` means the module's shared default cache.
- `config`: a dict from `reportgen.config.load_config()`; `None` means the built-in defaults.

Errors are `ReportError` (unknown field, unknown currency, malformed record) or its subclass
`PageError`.

## Layout

```
Sales by region (USD)
region            orders               total
--------------------------------------------
east                   1    USD 1,234,567.89
north                  2        USD 1,224.50
--------------------------------------------
Total                  3    USD 1,235,792.39
Page 1 of 1 | groups 1-2 of 2
```

Title, column header, a rule, one line per group of the page, a rule, the `Total` line and the
footer, joined by newlines (no newline after the footer). The columns are 16, 8 and 20
characters wide by default (name left-aligned, the others right-aligned). The `Total` line is
the total of the whole report, not of the page, so it is the same on every page.

Money is converted from US dollar cents with the configured integer rate, rounded to the
nearest minor unit of the currency (halves away from zero), and written in the style of the
currency:

| code | example             |
|------|---------------------|
| USD  | `USD 1,234,567.89`  |
| GBP  | `GBP 1,234,567.89`  |
| EUR  | `EUR 1.234.567,89`  |
| CHF  | `CHF 1'234'567.89`  |
| JPY  | `JPY 1,234,568`     |

A currency that has a rate but no style of its own is written in the USD style with its own
code. Each group total is converted on its own; the `Total` line converts the dollar total of
the whole report.

## Caching

Rendering needs `source.fetch()`, so every rendered page is kept in the cache.

- A request is identified by the source name and by every parameter that can change the
  text: `group_by`, `currency`, `sort`, `descending`, `page` and `page_size`.
- Defaults are resolved before the lookup: `currency=None` and `currency="usd"` are the same
  request as `currency="USD"` (with the default configuration), and `page_size=None` is the
  same request as `page_size=10`.
- Two identical requests on the same cache call `source.fetch()` once. The second one returns
  the same text and counts as a hit in `cache.stats()` (`hits`, `misses`, `entries`).
- Two requests that differ in any of those parameters never share an entry: each gets the text
  it would get from an empty cache.
- Different `ReportCache` objects share nothing. A cache belongs to one configuration.
- A request that raises an error leaves nothing in the cache.

## Pagination

The groups, after sorting, are cut into pages of `page_size` groups.

- The number of pages is the number of groups divided by `page_size`, rounded up, and at least
  1: a report without groups has exactly one page, which has no group lines.
- Pages are numbered from 1. A `page` below 1 or above the number of pages raises `PageError`
  with the message `page N out of range (1..M)`, where M is the number of pages.
- A `page_size` below 1 raises `PageError` with the message `page size must be at least 1`.
- The footer is `Page N of M | groups A-B of T`: A and B are the 1-based positions of the first
  and the last group of the page in the whole report, T is the number of groups. For a report
  without groups the footer is `Page 1 of 1 | no groups`.

## Configuration

`reportgen.config.load_config(path)` overlays the defaults with a JSON object: `title`,
`currency`, `page_size`, the column widths `name_width`, `count_width`, `money_width`,
`cache_entries`, and `rates` (integer micro-units of the currency per US dollar: 920000 means
0.92 per dollar).

## Tests

    python3 -m unittest discover -s tests
''',
            'reportgen/__init__.py': r'''"""reportgen: paginated sales summaries as plain text. README.md is the specification."""
from .cache import ReportCache
from .errors import ConfigError, PageError, ReportError
from .report import build_report
from .sources import CsvSource, ListSource

__all__ = ["ConfigError", "CsvSource", "ListSource", "PageError", "ReportCache", "ReportError", "build_report"]
''',
            'reportgen/aggregate.py': r'''"""Grouping, sorting and currency conversion. All money is integer arithmetic."""
from dataclasses import dataclass

from .errors import ReportError
from .sources import FIELDS, check_record

SORT_KEYS = ("name", "orders", "total")


@dataclass(frozen=True)
class Group:
    name: str
    orders: int
    total_cents: int   # US dollar cents


def summarise(records, group_by):
    """One Group per distinct value of the group_by field, in order of first appearance."""
    if group_by not in FIELDS:
        raise ReportError(f"cannot group by '{group_by}' (choose from {', '.join(FIELDS)})")
    orders = {}
    totals = {}
    for record in records:
        check_record(record)
        name = record[group_by]
        orders[name] = orders.get(name, 0) + 1
        totals[name] = totals.get(name, 0) + record["amount_cents"]
    return [Group(name, orders[name], totals[name]) for name in orders]


def sort_groups(groups, sort="name", descending=False):
    """Sort by name, orders or total. Groups that tie stay in ascending name order, also when descending."""
    if sort not in SORT_KEYS:
        raise ReportError(f"cannot sort by '{sort}' (choose from {', '.join(SORT_KEYS)})")
    by_name = sorted(groups, key=lambda g: g.name)
    if sort == "name":
        return by_name[::-1] if descending else by_name
    key = (lambda g: g.orders) if sort == "orders" else (lambda g: g.total_cents)
    # sorted() is stable and reverse=True keeps the original order of equal elements
    return sorted(by_name, key=key, reverse=descending)


def div_round(numerator, denominator):
    """Integer division rounded to nearest, halves away from zero (denominator > 0)."""
    sign = -1 if numerator < 0 else 1
    return sign * ((abs(numerator) * 2 + denominator) // (denominator * 2))


def convert(cents, rate, decimals):
    """US dollar cents to minor units of a currency with the given rate (micro-units per USD)."""
    return div_round(cents * rate * 10 ** decimals, 100 * 1000000)
''',
            'reportgen/cache.py': r'''"""A small least-recently-used cache for rendered pages."""
from collections import OrderedDict


def make_key(kind, *parts):
    """A hashable cache key: the kind of entry followed by the values that identify it."""
    for part in parts:
        hash(part)   # fail early, at the call site, on an unhashable part
    return (kind,) + tuple(parts)


class ReportCache:
    """Keeps up to max_entries values; the least recently used entry is dropped first."""

    def __init__(self, max_entries=64):
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.max_entries = max_entries
        self._entries = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key):
        """The cached value, or None; a hit makes the entry the most recently used."""
        if key in self._entries:
            self._entries.move_to_end(key)
            self._hits += 1
            return self._entries[key]
        self._misses += 1
        return None

    def put(self, key, value):
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def clear(self):
        self._entries.clear()

    def stats(self):
        return {"hits": self._hits, "misses": self._misses, "entries": len(self._entries)}

    def __len__(self):
        return len(self._entries)
''',
            'reportgen/config.py': r'''"""Configuration: built-in defaults, optionally overlaid by a JSON file."""
import json

from .errors import ConfigError

# Exchange rates are integers: micro-units of the currency per 1 USD (920000 = 0.92 per USD).
DEFAULTS = {
    "title": "Sales",
    "currency": "USD",
    "page_size": 10,
    "name_width": 16,
    "count_width": 8,
    "money_width": 20,
    "cache_entries": 64,
    "rates": {
        "USD": 1000000,
        "EUR": 920000,
        "GBP": 790000,
        "CHF": 880000,
        "JPY": 151500000,
    },
}

_INT_KEYS = ("page_size", "name_width", "count_width", "money_width", "cache_entries")


def default_config():
    """A fresh copy of the defaults (callers may modify it)."""
    config = dict(DEFAULTS)
    config["rates"] = dict(DEFAULTS["rates"])
    return config


def load_config(path=None):
    """Defaults overlaid by the JSON object in the file at path (None: just the defaults).

    Unknown keys are rejected. "rates" is merged code by code, every other key is replaced.
    """
    config = default_config()
    if path is None:
        return config
    try:
        with open(path, encoding="utf-8") as f:
            overlay = json.load(f)
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    if not isinstance(overlay, dict):
        raise ConfigError("config must be a JSON object")
    for key, value in overlay.items():
        if key not in DEFAULTS:
            raise ConfigError(f"unknown config key '{key}'")
        if key == "rates":
            if not isinstance(value, dict):
                raise ConfigError("rates must be an object")
            for code, rate in value.items():
                config["rates"][str(code).upper()] = rate
        else:
            config[key] = value
    return validate(config)


def validate(config):
    """Check types and ranges; returns the config."""
    for key in _INT_KEYS:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ConfigError(f"{key} must be a positive integer")
    for code, rate in config["rates"].items():
        if isinstance(rate, bool) or not isinstance(rate, int) or rate < 1:
            raise ConfigError(f"rate for {code} must be a positive integer")
    if str(config["currency"]).upper() not in config["rates"]:
        raise ConfigError(f"no exchange rate for default currency '{config['currency']}'")
    return config
''',
            'reportgen/errors.py': r'''"""Exceptions raised by reportgen."""


class ReportError(ValueError):
    """A request that cannot be answered (unknown field, unknown currency, bad record)."""


class ConfigError(ReportError):
    """A configuration file or value that is not usable."""


class PageError(ReportError):
    """A page number or page size outside the valid range."""
''',
            'reportgen/formatter.py': r'''"""Plain-text rendering: money in the style of its currency, fixed-width table lines."""

# currency code -> (thousands separator, decimal mark, decimals)
STYLES = {
    "USD": (",", ".", 2),
    "GBP": (",", ".", 2),
    "EUR": (".", ",", 2),
    "CHF": ("'", ".", 2),
    "JPY": (",", "", 0),
}
# A currency that has a rate but no style of its own is shown like US dollars.
FALLBACK_STYLE = STYLES["USD"]


def style_for(currency):
    return STYLES.get(currency, FALLBACK_STYLE)


def decimals_for(currency):
    return style_for(currency)[2]


def group_digits(digits, separator):
    """'1234567' -> '1,234,567' (digits only, no sign)."""
    head = len(digits) % 3 or 3
    parts = [digits[:head]]
    for start in range(head, len(digits), 3):
        parts.append(digits[start:start + 3])
    return separator.join(parts)


def format_money(minor, currency):
    """An amount in minor units as text, e.g. 123450 USD cents -> 'USD 1,234.50'."""
    separator, mark, decimals = style_for(currency)
    sign = "-" if minor < 0 else ""
    digits = str(abs(minor))
    if decimals:
        digits = digits.rjust(decimals + 1, "0")
        whole, fraction = digits[:-decimals], mark + digits[-decimals:]
    else:
        whole, fraction = digits, ""
    return f"{currency} {sign}{group_digits(whole, separator)}{fraction}"


def clip(name, width):
    """Names that do not fit the column end in '~'."""
    return name if len(name) <= width else name[:width - 1] + "~"


def table_line(name, orders, money, config):
    return (f"{clip(name, config['name_width']):<{config['name_width']}}"
            f"{orders:>{config['count_width']}}{money:>{config['money_width']}}")


def render_page(title, group_by, currency, rows, grand, footer, config):
    """The whole page as text.

    rows: (name, orders, minor units) of the groups on this page; grand: (orders, minor units)
    over every group of the report, not only this page.
    """
    width = config["name_width"] + config["count_width"] + config["money_width"]
    lines = [f"{title} by {group_by} ({currency})",
             table_line(group_by, "orders", "total", config),
             "-" * width]
    for name, orders, minor in rows:
        lines.append(table_line(name, orders, format_money(minor, currency), config))
    lines.append("-" * width)
    lines.append(table_line("Total", grand[0], format_money(grand[1], currency), config))
    lines.append(footer)
    return "\n".join(lines)
''',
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
    return total // page_size + 1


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
    # the query says which rows the report has, page and page size which window of them is shown
    return make_key("page", *astuple(request.query), request.page, request.page_size)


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
            'reportgen/sources.py': r'''"""Data sources. A source is anything with a `name` and a `fetch()` that returns the records.

A record is a dict with the text fields "region", "product" and "channel" and the integer
"amount_cents" (US dollar cents, may be negative for a refund).
"""
import csv

from .errors import ReportError

FIELDS = ("region", "product", "channel")


class ListSource:
    """Records held in memory."""

    def __init__(self, name, records):
        self.name = name
        self._records = [dict(r) for r in records]

    def fetch(self):
        return [dict(r) for r in self._records]


class CsvSource:
    """Records read from a CSV file with the header region,product,channel,amount_cents."""

    def __init__(self, name, path):
        self.name = name
        self.path = path

    def fetch(self):
        records = []
        with open(self.path, newline="", encoding="utf-8") as f:
            for number, row in enumerate(csv.DictReader(f), start=2):
                try:
                    row["amount_cents"] = int(row["amount_cents"])
                except (KeyError, TypeError, ValueError):
                    raise ReportError(f"{self.path}:{number}: bad amount_cents") from None
                records.append(row)
        return records


def check_record(record):
    """Raise ReportError unless the record has every field with the right type."""
    for field in FIELDS:
        if not isinstance(record.get(field), str):
            raise ReportError(f"record without a text '{field}': {record!r}")
    amount = record.get("amount_cents")
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise ReportError(f"record without an integer 'amount_cents': {record!r}")
''',
            'tests/test_report.py': r'''import unittest

from reportgen import ListSource, PageError, ReportCache, ReportError, build_report
from reportgen.formatter import format_money

SALES = [
    ("north", "widget", "web", 125000),
    ("north", "gadget", "shop", -2550),
    ("south", "gadget", "web", 99),
    ("east", "widget", "shop", 123456789),
    ("east", "widget", "web", 11),
]


def records(rows=SALES):
    return [{"region": r, "product": p, "channel": c, "amount_cents": a} for r, p, c, a in rows]


def sales_source():
    return ListSource("sales", records())


def catalogue(products):
    """One record of 1.00 USD per product p01, p02, ..."""
    return ListSource(f"catalogue-{products}",
                      records([("north", f"p{i:02d}", "web", 100) for i in range(1, products + 1)]))


class CountingSource:
    def __init__(self, name, rows):
        self.name = name
        self.rows = rows
        self.fetches = 0

    def fetch(self):
        self.fetches += 1
        return records(self.rows)


class LayoutTests(unittest.TestCase):
    def test_usd_page(self):
        text = build_report(sales_source())
        self.assertEqual(text.splitlines(), [
            "Sales by region (USD)",
            "region            orders               total",
            "--------------------------------------------",
            "east                   2    USD 1,234,568.00",
            "north                  2        USD 1,224.50",
            "south                  1            USD 0.99",
            "--------------------------------------------",
            "Total                  5    USD 1,235,793.49",
            "Page 1 of 1 | groups 1-3 of 3",
        ])

    def test_sort_by_total_descending(self):
        text = build_report(sales_source(), sort="total", descending=True, cache=ReportCache())
        names = [line.split()[0] for line in text.splitlines()[3:6]]
        self.assertEqual(names, ["east", "north", "south"])

    def test_unknown_group_field(self):
        with self.assertRaises(ReportError):
            build_report(sales_source(), group_by="colour", cache=ReportCache())


class MoneyStyleTests(unittest.TestCase):
    def test_format_money_styles(self):
        self.assertEqual(format_money(123456789, "USD"), "USD 1,234,567.89")
        self.assertEqual(format_money(-5, "GBP"), "GBP -0.05")
        self.assertEqual(format_money(1234568, "JPY"), "JPY 1,234,568")

    def test_eur_amounts_use_eur_separators(self):
        text = build_report(sales_source(), currency="EUR")
        self.assertIn("EUR 1.135.802,56", text, "the formatter did not write the amount in the EUR style")
        self.assertIn("Sales by region (EUR)", text)


class CacheTests(unittest.TestCase):
    def test_identical_requests_fetch_once(self):
        source = CountingSource("counted", SALES)
        cache = ReportCache()
        first = build_report(source, group_by="product", cache=cache)
        second = build_report(source, group_by="product", cache=cache)
        self.assertEqual(first, second)
        self.assertEqual(source.fetches, 1)
        self.assertEqual(cache.stats()["hits"], 1)

    def test_other_grouping_is_another_entry(self):
        source = CountingSource("counted", SALES)
        cache = ReportCache()
        by_region = build_report(source, group_by="region", cache=cache)
        by_channel = build_report(source, group_by="channel", cache=cache)
        self.assertNotEqual(by_region, by_channel)
        self.assertEqual(source.fetches, 2)


class PaginationTests(unittest.TestCase):
    def test_last_page_of_25(self):
        text = build_report(catalogue(25), group_by="product", page=3, cache=ReportCache())
        lines = text.splitlines()
        self.assertEqual(lines[3].split()[0], "p21")
        self.assertEqual(lines[7].split()[0], "p25")
        self.assertEqual(lines[-1], "Page 3 of 3 | groups 21-25 of 25")

    def test_page_past_the_end(self):
        with self.assertRaises(PageError) as caught:
            build_report(catalogue(25), group_by="product", page=4, cache=ReportCache())
        self.assertEqual(str(caught.exception), "page 4 out of range (1..3)")

    def test_single_short_page(self):
        text = build_report(catalogue(7), group_by="product", cache=ReportCache())
        self.assertEqual(text.splitlines()[-1], "Page 1 of 1 | groups 1-7 of 7")

    def test_empty_report(self):
        text = build_report(ListSource("empty", []), cache=ReportCache())
        self.assertEqual(text.splitlines()[-2:], [
            "Total                  0            USD 0.00",
            "Page 1 of 1 | no groups",
        ])


if __name__ == "__main__":
    unittest.main()
''',
        },
        "unchanged": ['tests/test_report.py', 'README.md'],
        "check": r'''PRELUDE = r"""
import json, sys
sys.path.insert(0, ".")
from reportgen import ListSource, PageError, ReportCache, ReportError, build_report

SALES = [("north", "widget", "web", 125000), ("north", "gadget", "shop", -2550), ("south", "gadget", "web", 99),
         ("east", "widget", "shop", 123456789), ("east", "widget", "web", 11), ("west", "doohickey", "phone", 5000000),
         ("south", "widget", "phone", 730000)]


def recs(rows):
    return [{"region": r, "product": p, "channel": c, "amount_cents": a} for r, p, c, a in rows]


def cat(n):
    return [("north", "p%02d" % i, "web", 12345 * i) for i in range(1, n + 1)]


class Src:
    def __init__(self, name, rows):
        self.name, self.rows, self.fetches = name, rows, 0

    def fetch(self):
        self.fetches += 1
        return recs(self.rows)


def err(fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception as e:
        return [type(e).__name__, str(e), isinstance(e, PageError), isinstance(e, ReportError)]
    return None


def fresh(rows, **k):
    return build_report(Src("fresh", rows), cache=ReportCache(), **k)

"""


def drive(body):
    return py_json(PRELUDE + body + "\nprint(json.dumps(out))\n", timeout=15)


def eq(got, want, what=""):
    assert got == want, f"{what}: got {got!r}, expected {want!r}"


USD_REGION = """Sales by region (USD)
region            orders               total
--------------------------------------------
east                   2    USD 1,234,568.00
north                  2        USD 1,224.50
south                  2        USD 7,300.99
west                   1       USD 50,000.00
--------------------------------------------
Total                  7    USD 1,293,093.49
Page 1 of 1 | groups 1-4 of 4"""

EUR_REGION = """Sales by region (EUR)
region            orders               total
--------------------------------------------
east                   2    EUR 1.135.802,56
north                  2        EUR 1.126,54
south                  2        EUR 6.716,91
west                   1       EUR 46.000,00
--------------------------------------------
Total                  7    EUR 1.189.646,01
Page 1 of 1 | groups 1-4 of 4"""

EUR_P3 = """Sales by product (EUR)
product           orders               total
--------------------------------------------
p21                    1        EUR 2.385,05
p22                    1        EUR 2.498,63
p23                    1        EUR 2.612,20
p24                    1        EUR 2.725,78
p25                    1        EUR 2.839,35
--------------------------------------------
Total                 25       EUR 36.911,55
Page 3 of 3 | groups 21-25 of 25"""

JPY_SIZE1 = """Sales by product (JPY)
product           orders               total
--------------------------------------------
p03                    1          JPY 56,108
--------------------------------------------
Total                  3         JPY 112,216
Page 3 of 3 | groups 3-3 of 3"""

EMPTY = """Sales by region (USD)
region            orders               total
--------------------------------------------
--------------------------------------------
Total                  0            USD 0.00
Page 1 of 1 | no groups"""


def c_visible():
    rc, out, err = sh([sys.executable, "-m", "unittest", "discover", "-s", "tests"], timeout=30)
    assert rc == 0, "the visible tests fail: " + (err.strip().splitlines() or ["?"])[-1]
    import re
    m = re.search(r"Ran (\d+) tests?", err)
    assert m and int(m[1]) >= 11, "the visible tests did not all run"


def c_usd_then_eur():
    out = drive("""
s = Src("sales", SALES); c = ReportCache()
out = [build_report(s, currency="USD", cache=c), build_report(s, currency="EUR", cache=c), s.fetches]
""")
    eq(out[0], USD_REGION, "USD page")
    eq(out[1], EUR_REGION, "EUR page after the USD page")
    eq(out[2], 2, "fetch() calls")


def c_eur_then_usd_default_cache():
    out = drive("""
s = Src("hidden-default", SALES)
out = [build_report(s, currency="EUR"), build_report(s, currency="USD"), build_report(s, currency="EUR"), s.fetches]
""")
    eq(out[0], EUR_REGION, "EUR page")
    eq(out[1], USD_REGION, "USD page after the EUR page")
    eq(out[2], EUR_REGION, "EUR page again")
    eq(out[3], 2, "fetch() calls")


def c_round_robin():
    out = drive("""
s = Src("sales", SALES); c = ReportCache()
codes = ["USD", "EUR", "JPY", "GBP", "CHF"]
first = [build_report(s, currency=k, cache=c) for k in codes]
again = [build_report(s, currency=k, cache=c) for k in codes]
want = [fresh(SALES, currency=k) for k in codes]
out = {"first": first, "again": again, "want": want, "fetches": s.fetches, "stats": c.stats()}
""")
    eq(out["first"], out["want"], "first round")
    eq(out["again"], out["want"], "second round")
    assert len(set(out["want"])) == 5
    for code, text in zip(["USD", "EUR", "JPY", "GBP", "CHF"], out["first"]):
        assert text.startswith(f"Sales by region ({code})"), f"title of the {code} page: {text.splitlines()[0]!r}"
    eq(out["fetches"], 5, "fetch() calls")
    eq(out["stats"]["hits"], 5, "cache hits")
    eq(out["stats"]["entries"], 5, "cache entries")


def c_identical_twice():
    out = drive("""
s = Src("sales", SALES); c = ReportCache()
k = dict(group_by="product", currency="GBP", sort="total", descending=True, page=2, page_size=2)
out = [build_report(s, cache=c, **k), build_report(s, cache=c, **k), build_report(s, cache=c, **k),
       fresh(SALES, **k), s.fetches, c.stats()]
""")
    eq(out[0], out[3], "first text")
    eq(out[1], out[3], "second text")
    eq(out[2], out[3], "third text")
    eq(out[4], 1, "fetch() calls for three identical requests")
    eq(out[5], {"hits": 2, "misses": 1, "entries": 1}, "cache.stats()")


VARY = """
s = Src("sales", ROWS); c = ReportCache()
got = [build_report(s, cache=c, **k) for k in REQS]
n1 = s.fetches
again = [build_report(s, cache=c, **k) for k in REQS]
out = {"got": got, "again": again, "want": [fresh(ROWS, **k) for k in REQS], "n1": n1, "n2": s.fetches}
"""


def vary(setup, n):
    out = drive(setup + VARY)
    for i in range(n):
        eq(out["got"][i], out["want"][i], f"request {i + 1} on a shared cache")
        eq(out["again"][i], out["want"][i], f"request {i + 1} repeated")
    assert len(set(out["want"])) == n, "the requests of this case should all differ"
    eq(out["n1"], n, "fetch() calls for distinct requests")
    eq(out["n2"], n, "fetch() calls after repeating every request")


def c_vary_query():
    vary("""
ROWS = SALES
REQS = [dict(group_by="region"), dict(group_by="product"), dict(group_by="channel"),
        dict(group_by="region", sort="total"), dict(group_by="region", sort="orders"),
        dict(group_by="region", sort="total", descending=True), dict(group_by="region", descending=True)]
""", 7)


def c_vary_window_and_currency():
    vary("""
ROWS = cat(8)
REQS = [dict(group_by="product", currency=k, page=p, page_size=z)
        for k in ("EUR", "GBP", "JPY") for p, z in ((1, 3), (2, 3), (1, 5), (2, 5))]
""", 12)


def c_defaults_resolved():
    out = drive("""
s = Src("sales", SALES); c = ReportCache()
texts = [build_report(s, cache=c), build_report(s, currency="usd", page_size=10, cache=c),
         build_report(s, currency="USD", cache=c), build_report(s, page_size=10, cache=c)]
out = [texts, s.fetches, c.stats()["hits"]]
""")
    eq(out[0], [USD_REGION] * 4, "texts")
    eq(out[1], 1, "fetch() calls for four spellings of the same request")
    eq(out[2], 3, "cache hits")


def c_same_name_shares_other_name_does_not():
    out = drive("""
a = Src("sales", SALES); b = Src("sales", SALES); other = Src("returns", SALES[:2]); c = ReportCache()
t = [build_report(a, currency="EUR", cache=c), build_report(b, currency="EUR", cache=c),
     build_report(other, currency="EUR", cache=c)]
out = [t, a.fetches, b.fetches, other.fetches, fresh(SALES[:2], currency="EUR")]
""")
    eq(out[0][0], EUR_REGION, "first source")
    eq(out[0][1], EUR_REGION, "second source with the same name")
    eq(out[0][2], out[4], "source with another name")
    eq(out[1:4], [1, 0, 1], "fetch() calls")


def c_separate_caches_and_default_cache():
    out = drive("""
s = Src("sales", SALES); c1 = ReportCache(); c2 = ReportCache()
build_report(s, cache=c1); build_report(s, cache=c2); build_report(s, cache=c1)
d = Src("hidden-default-2", SALES)
build_report(d, currency="CHF"); build_report(d, currency="CHF")
out = [s.fetches, d.fetches, c1.stats(), c2.stats()]
""")
    eq(out[0], 2, "fetch() calls with two caches")
    eq(out[1], 1, "fetch() calls through the default cache")
    eq(out[2], {"hits": 1, "misses": 1, "entries": 1}, "first cache")
    eq(out[3], {"hits": 0, "misses": 1, "entries": 1}, "second cache")


def c_error_leaves_nothing():
    out = drive("""
s = Src("sales", cat(5)); c = ReportCache()
e = err(build_report, s, group_by="product", page=9, page_size=2, cache=c)
entries = c.stats()["entries"]
out = [e, entries, build_report(s, group_by="product", page=3, page_size=2, cache=c).splitlines()[-1]]
""")
    eq(out[0][:2], ["PageError", "page 9 out of range (1..3)"], "error")
    eq(out[1], 0, "cache entries after a failed request")
    eq(out[2], "Page 3 of 3 | groups 5-5 of 5", "footer")


def c_exact_multiple_footers():
    out = drive("""
s = Src("cat", cat(20)); c = ReportCache()
out = [build_report(s, group_by="product", page=p, cache=c).splitlines() for p in (1, 2)]
""")
    eq(out[0][-1], "Page 1 of 2 | groups 1-10 of 20", "footer of page 1")
    eq(out[1][-1], "Page 2 of 2 | groups 11-20 of 20", "footer of page 2")
    eq(len(out[1]), 16, "lines of page 2")
    eq(out[1][3].split()[0], "p11", "first group of page 2")
    eq(out[1][12].split()[0], "p20", "last group of page 2")


def c_exact_multiple_past_end():
    out = drive("""
s = Src("cat", cat(20)); c = ReportCache()
out = [err(build_report, s, group_by="product", page=3, cache=c),
       err(build_report, Src("c6", cat(6)), group_by="product", page=4, page_size=2, cache=c)]
""")
    assert out[0] is not None, "page 3 of a 20-group report with 10 per page must raise PageError"
    eq(out[0][:3], ["PageError", "page 3 out of range (1..2)", True], "error")
    assert out[1] is not None, "page 4 of a 6-group report with 2 per page must raise PageError"
    eq(out[1][:2], ["PageError", "page 4 out of range (1..3)"], "error")


def c_page_size_equals_total():
    out = drive("""
s = Src("cat", cat(7)); c = ReportCache()
out = [build_report(s, group_by="product", page_size=7, cache=c).splitlines()[-1],
       err(build_report, s, group_by="product", page=2, page_size=7, cache=c)]
""")
    eq(out[0], "Page 1 of 1 | groups 1-7 of 7", "footer")
    assert out[1] is not None, "page 2 must raise PageError"
    eq(out[1][:2], ["PageError", "page 2 out of range (1..1)"], "error")


def c_page_size_one():
    out = drive("""
s = Src("cat", cat(3)); c = ReportCache()
out = [build_report(s, group_by="product", currency="JPY", page=3, page_size=1, cache=c),
       build_report(s, group_by="product", currency="JPY", page=1, page_size=1, cache=c).splitlines()[-1],
       err(build_report, s, group_by="product", page=4, page_size=1, cache=c)]
""")
    eq(out[0], JPY_SIZE1, "page 3")
    eq(out[1], "Page 1 of 3 | groups 1-1 of 3", "footer of page 1")
    assert out[2] is not None, "page 4 must raise PageError"
    eq(out[2][:2], ["PageError", "page 4 out of range (1..3)"], "error")


def c_partial_last_page_two_currencies():
    out = drive("""
s = Src("cat", cat(25)); c = ReportCache()
usd = build_report(s, group_by="product", page=3, cache=c)
out = [usd.splitlines()[0], usd.splitlines()[-1], build_report(s, group_by="product", currency="eur", page=3, cache=c)]
""")
    eq(out[0], "Sales by product (USD)", "title")
    eq(out[1], "Page 3 of 3 | groups 21-25 of 25", "footer")
    eq(out[2], EUR_P3, "EUR page 3 after USD page 3")


def c_empty_report():
    out = drive("""
c = ReportCache(); s = Src("none", [])
out = [build_report(s, cache=c), err(build_report, s, page=2, cache=c),
       build_report(s, page_size=1, cache=c).splitlines()[-1], err(build_report, s, page=2, page_size=1, cache=c)]
""")
    eq(out[0], EMPTY, "empty report")
    eq(out[1][:2], ["PageError", "page 2 out of range (1..1)"], "error")
    eq(out[2], "Page 1 of 1 | no groups", "footer with page size 1")
    eq(out[3][:2], ["PageError", "page 2 out of range (1..1)"], "error with page size 1")


def c_bad_page_and_size():
    out = drive("""
s = Src("cat", cat(25)); c = ReportCache()
out = [err(build_report, s, group_by="product", page=0, cache=c),
       err(build_report, s, group_by="product", page_size=0, cache=c),
       err(build_report, s, group_by="product", page=-1, page_size=5, cache=c)]
""")
    eq(out[0], ["PageError", "page 0 out of range (1..3)", True, True], "page 0")
    eq(out[1], ["PageError", "page size must be at least 1", True, True], "page size 0")
    eq(out[2][:2], ["PageError", "page -1 out of range (1..5)"], "page -1")


case("visible_tests", c_visible)
case("usd_then_eur", c_usd_then_eur)
case("eur_then_usd_default_cache", c_eur_then_usd_default_cache)
case("currency_round_robin", c_round_robin)
case("identical_requests_fetch_once", c_identical_twice)
case("vary_query", c_vary_query)
case("vary_window_and_currency", c_vary_window_and_currency)
case("defaults_resolved", c_defaults_resolved)
case("source_identified_by_name", c_same_name_shares_other_name_does_not)
case("separate_caches", c_separate_caches_and_default_cache)
case("error_leaves_nothing", c_error_leaves_nothing)
case("exact_multiple_footers", c_exact_multiple_footers)
case("exact_multiple_past_end", c_exact_multiple_past_end)
case("page_size_equals_total", c_page_size_equals_total)
case("page_size_one", c_page_size_one)
case("partial_last_page_two_currencies", c_partial_last_page_two_currencies)
case("empty_report", c_empty_report)
case("bad_page_and_size", c_bad_page_and_size)
finish()
''',
    },
    # ==================== c_port ====================
    {
        "id": 'c_port',
        "prompt": ('codec.c is the C reference implementation of a small block codec (a check word, a prediction '
                   'stage, an LZ-style packer over a ring-buffer history, and a frame format). Port it to Python: '
                   'write codec.py with the functions listed in PORTING.md (checksum16, predict_encode, '
                   'predict_decode, lz_pack, lz_unpack, frame_pack, frame_unpack), each taking bytes and returning '
                   'exactly the bytes the C program prints for the same input (checksum16 returns the 16-bit '
                   'integer), and raising ValueError exactly where the C program prints ERR. The output must be '
                   'byte-identical to the C reference for every input up to 8192 bytes (C integer semantics, the '
                   "packer's exact choices, every limit and every rejected input included); hidden tests compare "
                   'codec.py with a freshly compiled codec.c on many inputs of all sizes, valid and corrupted. '
                   'vectors.txt has a few known vectors; you can build the reference with cc -std=c99 -O1 -o codec '
                   'codec.c to produce more. Use only the Python standard library, and do not change codec.c, '
                   'vectors.txt or PORTING.md.'),
        "files": {
            'PORTING.md': r'''# Porting the K5 codec to Python

`codec.c` is the reference implementation that runs on the loggers. The analysis
tools are written in Python and need the same codec as a module, `codec.py`,
producing **exactly the same bytes** as the C program for every input.

## API to provide in `codec.py`

One function per operation of the C program (`./codec OP`):

| OP        | Python function                          |
|-----------|------------------------------------------|
| `sum`     | `checksum16(data: bytes) -> int`         |
| `penc`    | `predict_encode(data: bytes) -> bytes`   |
| `pdec`    | `predict_decode(data: bytes) -> bytes`   |
| `pack`    | `lz_pack(data: bytes) -> bytes`          |
| `unpack`  | `lz_unpack(data: bytes) -> bytes`        |
| `frame`   | `frame_pack(data: bytes) -> bytes`       |
| `unframe` | `frame_unpack(data: bytes) -> bytes`     |

- `data` is the decoded input (the bytes that the C program reads as hex).
- The result is the bytes that the C program prints as hex; `checksum16`
  returns the 16-bit value that `sum` prints as four hex digits.
- Wherever the C program prints `ERR` for an input, the Python function must
  raise `ValueError` for it (and only there).
- The functions are never called with more than 8192 bytes (the C program's
  `IO_CAP`), so that limit of `main()` needs no port. All other limits do.
- Standard library only. `codec.c` is the specification: do not change it.

## Checking the port

`vectors.txt` holds a few known vectors, one per line: `OP INPUT OUTPUT`, with
hex strings, `-` for an empty string and `ERR` for a rejected input. They are
examples, not a complete test: build the reference
(`cc -std=c99 -O1 -o codec codec.c`) and compare more inputs of your own.
''',
            'codec.c': r'''/*
 * codec.c - reference implementation of the K5 block codec (sensor log frames).
 *
 * Build:  cc -std=c99 -O1 -o codec codec.c
 * Use:    echo 0a0b0c | ./codec OP
 *
 * OP is one of  sum  penc  pdec  pack  unpack  frame  unframe.  The input is one
 * hex string on stdin (whitespace is ignored), the output one line: the result
 * as lower-case hex (an empty line for an empty result), four hex digits for
 * `sum`, or the word ERR when the input is rejected.
 *
 * A K5 frame is
 *     byte 0      0xC5
 *     byte 1      mode: 0 = payload is the predicted block, 1 = it is also packed
 *     byte 2..3   length of the original block, little endian
 *     ...         payload
 *     last two    check word, BIG endian
 * The code only relies on behaviour the C standard defines, so every platform
 * prints the same bytes.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_IN     4096u   /* largest block pack and frame accept */
#define OUT_CAP    8192u   /* largest result of a stand-alone unpack */
#define IO_CAP     8192u   /* largest input main() reads */
#define MIN_MATCH  3u
#define MAX_MATCH  18u
#define LAZY_BELOW 8u      /* matches shorter than this look one byte ahead */
#define RING_MAX   255u    /* largest distance a match token can carry */
#define MAGIC      0xC5u

/* ---- check word ------------------------------------------------------- */

static uint16_t checksum16(const uint8_t *p, size_t n)
{
    uint16_t a = 0x1D0F, b = 0, w = 0xFFF1;
    for (size_t i = 0; i < n; i++) {
        unsigned s = (unsigned)(i & 7u);
        uint8_t rot = (uint8_t)((p[i] << s) | (p[i] >> (8u - s)));
        a = (uint16_t)(a * 251u + rot + w);
        b = (uint16_t)(b + (a >> 3) + (a << 9));
        b ^= (uint16_t)(b >> 11);
        if (a & 1u)
            b = (uint16_t)(b - (a >> 1));
        w = (uint16_t)(w + 0x3D);
    }
    return (uint16_t)(a ^ (b * 3u));
}

/* ---- prediction stage -------------------------------------------------- */

/* p1 is the previous sample, p2 the one before it */
static int predict(int p1, int p2)
{
    int slope = p1 - p2;                 /* -255 .. 255 */
    return p1 + slope / 2 + slope % 4;   /* may leave 0 .. 255 */
}

static void predict_encode(const uint8_t *in, size_t n, uint8_t *out)
{
    int p1 = 0, p2 = 0;
    for (size_t i = 0; i < n; i++) {
        int cur = in[i];
        int r = (uint8_t)(cur - predict(p1, p2));        /* residual mod 256 */
        if (r > 127)
            r -= 256;                                    /* -128 .. 127 */
        out[i] = (uint8_t)(r < 0 ? -2 * r - 1 : 2 * r);  /* sign goes to bit 0 */
        p2 = p1;
        p1 = cur;
    }
}

static void predict_decode(const uint8_t *in, size_t n, uint8_t *out)
{
    int p1 = 0, p2 = 0;
    for (size_t i = 0; i < n; i++) {
        int z = in[i];
        int r = (z & 1) ? -(z / 2) - 1 : z / 2;
        int cur = (uint8_t)(predict(p1, p2) + r);
        out[i] = (uint8_t)cur;
        p2 = p1;
        p1 = cur;
    }
}

/* ---- history ring ------------------------------------------------------ */

typedef struct {
    uint8_t slot[256];
    uint8_t head;   /* next slot to write; 255 + 1 wraps to 0 */
    uint8_t fill;   /* bytes that can be referenced, saturates at RING_MAX */
} ring_t;

static void ring_push(ring_t *r, uint8_t b)
{
    r->slot[r->head] = b;
    r->head = (uint8_t)(r->head + 1u);
    if (r->fill < RING_MAX)
        r->fill++;
}

/* the byte pushed `back` pushes ago; 1 is the newest */
static uint8_t ring_back(const ring_t *r, unsigned back)
{
    return r->slot[(uint8_t)(r->head - back)];
}

/* ---- packer ------------------------------------------------------------
 * Token stream:
 *   0x00..0x7F       literal run: (token + 1) bytes follow, 1 .. 128
 *   0x80 | (L - 3)   match of L = 3 .. 18 bytes, one distance byte follows
 *                    (1 .. 255, counted back from the write position; the
 *                    copy may overlap the bytes it produces)
 * Bits 4..6 of a match token are reserved and must be zero.
 */

/* longest match for look[0 .. avail) in the ring; the nearest one wins a tie */
static unsigned find_match(const ring_t *r, const uint8_t *look, size_t avail, unsigned *dist)
{
    unsigned limit = avail < MAX_MATCH ? (unsigned)avail : MAX_MATCH;
    unsigned best = 0;
    *dist = 0;
    for (unsigned d = 1; d <= r->fill; d++) {
        unsigned k = 0;
        while (k < limit) {
            uint8_t h = k < d ? ring_back(r, d - k) : look[k - d];
            if (h != look[k])
                break;
            k++;
        }
        if (k > best) {
            best = k;
            *dist = d;
        }
    }
    return best;
}

static size_t put_literals(const uint8_t *lit, size_t count, uint8_t *out, size_t o)
{
    out[o++] = (uint8_t)(count - 1u);
    memcpy(out + o, lit, count);
    return o + count;
}

/* out must hold n + n / 128 + 1 bytes */
static size_t lz_pack(const uint8_t *in, size_t n, uint8_t *out)
{
    ring_t ring;
    size_t i = 0, o = 0, lit_start = 0, lit_count = 0;
    memset(&ring, 0, sizeof ring);
    while (i < n) {
        unsigned dist, next_dist, pushed = 0;
        unsigned len = find_match(&ring, in + i, n - i, &dist);
        if (len >= MIN_MATCH && len < LAZY_BELOW && i + 1 < n) {
            ring_push(&ring, in[i]);
            pushed = 1;
            if (find_match(&ring, in + i + 1, n - i - 1, &next_dist) > len + 1u)
                len = 0;   /* a clearly longer match starts one byte later */
        }
        if (len < MIN_MATCH) {
            if (!pushed)
                ring_push(&ring, in[i]);
            if (lit_count == 0)
                lit_start = i;
            i++;
            if (++lit_count == 128) {
                o = put_literals(in + lit_start, lit_count, out, o);
                lit_count = 0;
            }
            continue;
        }
        if (lit_count) {
            o = put_literals(in + lit_start, lit_count, out, o);
            lit_count = 0;
        }
        out[o++] = (uint8_t)(0x80u | (len - MIN_MATCH));
        out[o++] = (uint8_t)dist;
        for (unsigned k = pushed; k < len; k++)
            ring_push(&ring, in[i + k]);
        i += len;
    }
    if (lit_count)
        o = put_literals(in + lit_start, lit_count, out, o);
    return o;
}

/* returns the unpacked length, or -1 for a malformed stream or more than cap bytes */
static long lz_unpack(const uint8_t *in, size_t n, uint8_t *out, size_t cap)
{
    ring_t ring;
    size_t i = 0, o = 0;
    memset(&ring, 0, sizeof ring);
    while (i < n) {
        unsigned t = in[i++];
        if (t < 0x80u) {
            unsigned run = t + 1u;
            if (i + run > n || o + run > cap)
                return -1;
            for (unsigned k = 0; k < run; k++) {
                out[o++] = in[i];
                ring_push(&ring, in[i++]);
            }
        } else {
            unsigned len = (t & 0x0Fu) + MIN_MATCH, d;
            if ((t & 0x70u) || i >= n)
                return -1;
            d = in[i++];
            if (d == 0 || d > ring.fill || o + len > cap)
                return -1;
            for (unsigned k = 0; k < len; k++) {
                uint8_t b = ring_back(&ring, d);
                out[o++] = b;
                ring_push(&ring, b);
            }
        }
    }
    return (long)o;
}

/* ---- frames ------------------------------------------------------------ */

static uint16_t check_word(const uint8_t *block, size_t n, size_t payload_len, unsigned mode)
{
    return (uint16_t)(checksum16(block, n) ^ (uint16_t)(payload_len * 0x0101u + mode));
}

/* n <= MAX_IN; out must hold n + 6 bytes; returns the frame length */
static long frame_pack(const uint8_t *in, size_t n, uint8_t *out)
{
    static uint8_t stage[MAX_IN], packed[2 * MAX_IN];
    size_t plen;
    unsigned mode;
    uint16_t ck;
    predict_encode(in, n, stage);
    plen = lz_pack(stage, n, packed);
    mode = plen < n ? 1u : 0u;      /* packed only when that is strictly shorter */
    if (!mode)
        plen = n;
    ck = check_word(in, n, plen, mode);
    out[0] = (uint8_t)MAGIC;
    out[1] = (uint8_t)mode;
    out[2] = (uint8_t)(n & 0xFFu);
    out[3] = (uint8_t)(n >> 8);
    memcpy(out + 4, mode ? packed : stage, plen);
    out[4 + plen] = (uint8_t)(ck >> 8);
    out[5 + plen] = (uint8_t)(ck & 0xFFu);
    return (long)(plen + 6);
}

/* out must hold MAX_IN bytes; returns the block length or -1 */
static long frame_unpack(const uint8_t *in, size_t n, uint8_t *out)
{
    static uint8_t stage[MAX_IN];
    size_t orig, plen;
    uint16_t ck;
    if (n < 6 || in[0] != MAGIC || in[1] > 1)
        return -1;
    orig = (size_t)in[2] | ((size_t)in[3] << 8);
    plen = n - 6;
    if (orig > MAX_IN)
        return -1;
    if (in[1] == 0) {
        if (plen != orig)
            return -1;
        memcpy(stage, in + 4, plen);
    } else if (lz_unpack(in + 4, plen, stage, MAX_IN) != (long)orig) {
        return -1;
    }
    predict_decode(stage, orig, out);
    ck = check_word(out, orig, plen, in[1]);
    if (in[n - 2] != (ck >> 8) || in[n - 1] != (ck & 0xFFu))
        return -1;
    return (long)orig;
}

/* ---- command line ------------------------------------------------------ */

static uint8_t g_in[IO_CAP], g_out[2 * OUT_CAP];

static int hex_digit(int c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* reads the hex input into g_in; -1 for bad hex or more than IO_CAP bytes */
static long read_hex(void)
{
    long n = 0;
    int c, hi = -1;
    while ((c = getchar()) != EOF) {
        int v;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t')
            continue;
        v = hex_digit(c);
        if (v < 0)
            return -1;
        if (hi < 0) {
            hi = v;
        } else {
            if (n == (long)IO_CAP)
                return -1;
            g_in[n++] = (uint8_t)(hi * 16 + v);
            hi = -1;
        }
    }
    return hi < 0 ? n : -1;
}

int main(int argc, char **argv)
{
    long n, m = -1;
    const char *op = argc == 2 ? argv[1] : "";
    n = read_hex();
    if (n < 0) {
        puts("ERR");
        return 1;
    }
    if (!strcmp(op, "sum")) {
        printf("%04x\n", (unsigned)checksum16(g_in, (size_t)n));
        return 0;
    } else if (!strcmp(op, "penc")) {
        predict_encode(g_in, (size_t)n, g_out);
        m = n;
    } else if (!strcmp(op, "pdec")) {
        predict_decode(g_in, (size_t)n, g_out);
        m = n;
    } else if (!strcmp(op, "pack")) {
        if (n <= (long)MAX_IN)
            m = (long)lz_pack(g_in, (size_t)n, g_out);
    } else if (!strcmp(op, "unpack")) {
        m = lz_unpack(g_in, (size_t)n, g_out, OUT_CAP);
    } else if (!strcmp(op, "frame")) {
        if (n <= (long)MAX_IN)
            m = frame_pack(g_in, (size_t)n, g_out);
    } else if (!strcmp(op, "unframe")) {
        m = frame_unpack(g_in, (size_t)n, g_out);
    } else {
        fprintf(stderr, "usage: codec sum|penc|pdec|pack|unpack|frame|unframe < hex\n");
        return 2;
    }
    if (m < 0) {
        puts("ERR");
        return 1;
    }
    for (long i = 0; i < m; i++)
        printf("%02x", g_out[i]);
    putchar('\n');
    return 0;
}
''',
            'vectors.txt': r'''sum 68656c6c6f 930e
penc 0a0c0f0f09c803 140900070b774d
pdec 14040301191f66 0a13161910fba6
pack 61626361626361626361626361626378 0261626389030078
pack 07070707070707070707070707070707070707070707070707070707070707070707070707070707 00078f018f018001
unpack 0261626389030078 61626361626361626361626361626378
unpack 00418005 ERR
frame 73656e736f722d37206f6b3b2073656e736f722d38206f6b3b2073656e736f722d39206f6b c50125000ee69324000d0a915a3bba5b5b05c673820d025c3fb6870d035e3db85be5e8
frame 32333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f c5011e00026433008f0186011b9b
unframe c5010c0001020087013dca 0102030405060708090a0b0c
''',
        },
        "unchanged": ['codec.c', 'vectors.txt', 'PORTING.md'],
        "check": r'''# hidden check of c_port: codec.py must print what the pristine codec.c prints, vector by vector
import shutil
import tempfile

#EMBED CODEC_C codec.c

FN = {"sum": "checksum16", "penc": "predict_encode", "pdec": "predict_decode", "pack": "lz_pack",
      "unpack": "lz_unpack", "frame": "frame_pack", "unframe": "frame_unpack"}

TMP = tempfile.mkdtemp(prefix="k5ref-")
BIN = os.path.join(TMP, "codec")
REF_ERR = ""
try:
    with open(os.path.join(TMP, "codec.c"), "w") as f:
        f.write(CODEC_C)
    _rc, _out, _err = sh(["cc", "-std=c99", "-O1", "-o", BIN, os.path.join(TMP, "codec.c")], timeout=60)
    if _rc != 0:
        REF_ERR = "cc failed: " + _err.strip()[-200:]
except BaseException as e:
    REF_ERR = f"cc could not run: {e}"

_REF_CACHE = {}


def cref(op, data):
    """What the C reference prints for this input: a hex string, or ERR."""
    assert not REF_ERR, "the reference codec.c could not be built: " + REF_ERR
    key = (op, bytes(data))
    if key not in _REF_CACHE:
        rc, out, err = sh([BIN, op], timeout=20, stdin_text=bytes(data).hex())
        assert rc in (0, 1), f"reference failed: {rc} {err[:100]}"
        _REF_CACHE[key] = out.strip()
    return _REF_CACHE[key]


def cbytes(op, data):
    out = cref(op, data)
    assert out != "ERR", f"reference rejected a {op} input of the check"
    return bytes.fromhex(out)


DRIVER = r"""
import json, sys
items = json.load(sys.stdin)
import codec
out = []
for fn, h in items:
    data = bytes.fromhex(h)
    try:
        r = getattr(codec, fn)(data)
    except ValueError:
        out.append("ERR")
        continue
    except Exception as e:
        out.append("raised " + type(e).__name__)
        continue
    if fn == "checksum16":
        out.append("%04x" % r if isinstance(r, int) and 0 <= r <= 0xFFFF else "wrong type " + type(r).__name__)
    else:
        out.append(bytes(r).hex() if isinstance(r, (bytes, bytearray)) else "wrong type " + type(r).__name__)
print(json.dumps(out))
"""


def vectors(items, expect=None):
    """items: (op, bytes or a callable returning bytes). expect: optional 'ERR' / 'ok' per item (self-check)."""
    items = [(op, d() if callable(d) else d) for op, d in (items() if callable(items) else items)]
    want = [cref(op, d) for op, d in items]
    for k, e in enumerate(expect or []):
        assert (want[k] == "ERR") == (e == "ERR"), f"check bug: vector {k} is {want[k][:20]}, meant {e}"
    rc, out, err = sh([sys.executable, "-c", DRIVER], timeout=40,
                      stdin_text=json.dumps([(FN[op], d.hex()) for op, d in items]))
    assert rc == 0, "codec.py failed: " + (err.strip().splitlines() or ["no stderr"])[-1][:200]
    got = json.loads(out.strip().splitlines()[-1])
    for (op, d), w, g in zip(items, want, got):
        assert w == g, f"{FN[op]} on {len(d)} bytes ({d[:6].hex()}..): reference {w[:32]}.. got {g[:32]}.."


# ---- deterministic data -----------------------------------------------------

def lcg(seed):
    x = seed
    while True:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        yield (x >> 16) & 0xFF


def rnd(seed, n):
    g = lcg(seed)
    return bytes(next(g) for _ in range(n))


def alpha(seed, n, letters=b"abcd"):
    g = lcg(seed)
    return bytes(letters[next(g) % len(letters)] for _ in range(n))


def periodic(seed, period, n):
    return (rnd(seed, period) * (n // period + 1))[:n]


def walk(seed, n):
    g, v, out = lcg(seed), 100, bytearray()
    for _ in range(n):
        v = (v + next(g) % 7 - 3) & 0xFF
        out.append(v)
    return bytes(out)


def copies(seed, n):
    g, out = lcg(seed), bytearray()
    while len(out) < n:
        if out and next(g) % 5 < 3:
            d = 1 + (next(g) * 256 + next(g)) % min(len(out), 300)
            for _ in range(1 + next(g) % 30):
                out.append(out[-d])
        else:
            out.append(next(g))
    return bytes(out[:n])


def literal_stream(data):
    out = bytearray()
    for i in range(0, len(data), 128):
        chunk = data[i:i + 128]
        out += bytes([len(chunk) - 1]) + chunk
    return bytes(out)


def mutate(seed, data, count):
    g, out = lcg(seed), []
    for _ in range(count):
        m = bytearray(data)
        pos = (next(g) * 256 + next(g)) % len(m)
        if next(g) % 4 == 0:
            m = m[:pos]
        else:
            m[pos] ^= 1 + next(g) % 255
        out.append(bytes(m))
    return out


def make_frame(block, mode, payload, length=None):
    """A frame with a correct check word for any mode / payload (also ones the packer would not write)."""
    ck = int(cref("sum", block), 16) ^ ((len(payload) * 0x0101 + mode) & 0xFFFF)
    n = len(block) if length is None else length
    return bytes([0xC5, mode, n & 0xFF, n >> 8]) + payload + bytes([ck >> 8, ck & 0xFF])


EXT = bytes([0, 255, 128, 127, 1])
A4, CP, WK = alpha(17, 1800), copies(24, 2000), walk(29, 2500)

# ---- cases ------------------------------------------------------------------

case("sum_small", vectors, [("sum", d) for d in (b"", b"\x00", b"\xff", b"a", rnd(1, 7), rnd(2, 8), rnd(3, 9))])
case("sum_300", vectors, [("sum", rnd(4, 300)), ("sum", alpha(5, 300))])
case("sum_constant_4096", vectors, [("sum", b"\xff" * 4096), ("sum", b"\x00" * 4096)])
case("sum_8192", vectors, [("sum", rnd(6, 8192))])

case("penc_small", vectors, [("penc", d) for d in (b"", b"\x05", bytes([5, 6]), bytes([0, 255]),
                                                    bytes([255, 0, 255, 0, 255]), bytes([9, 4, 0, 250]))])
case("penc_ramps", vectors, [("penc", bytes(range(256))), ("penc", bytes(range(255, -1, -1))),
                             ("penc", bytes((i * 37) & 255 for i in range(300))),
                             ("penc", bytes((-i * 5 + (i // 7) * 3) & 255 for i in range(300)))])
case("penc_random", vectors, [("penc", rnd(7, 700))])
case("penc_extremes", vectors, [("penc", bytes(EXT[b % 5] for b in rnd(30, 600)))])
case("penc_walk", vectors, [("penc", walk(31, 1500))])
case("pdec_random", vectors, [("pdec", rnd(8, 700)), ("pdec", b"\xff" * 300), ("pdec", b"\xfe" * 300),
                              ("pdec", bytes(range(256)))])
case("pdec_of_penc", vectors, [("pdec", lambda: cbytes("penc", rnd(9, 900))),
                               ("pdec", lambda: cbytes("penc", walk(32, 900)))])

case("pack_tiny", vectors, [("pack", d) for d in (b"", b"a", b"ab", b"abc", b"aaa", b"aaaa", b"abab",
                                                  b"ababab", b"abcabc", b"abcdabcd")])
case("pack_runs", vectors, [("pack", b"\x07" * 1000)] + [("pack", b"\x00" * n) for n in (19, 20, 21, 22, 40)])
case("pack_short_periods", vectors, [("pack", periodic(10, 5, 700)), ("pack", periodic(11, 2, 37)),
                                     ("pack", periodic(12, 3, 100))])
case("pack_incompressible", vectors, [("pack", rnd(13, 600)), ("pack", rnd(14, 128)), ("pack", rnd(15, 129)),
                                      ("pack", rnd(16, 257))])
case("pack_four_letters", vectors, [("pack", A4)])
case("pack_two_three_letters", vectors, [("pack", alpha(18, 900, b"xy")), ("pack", alpha(19, 900, b"pqr"))])
case("pack_window_edge", vectors, [("pack", periodic(20, 254, 800)), ("pack", periodic(21, 255, 800)),
                                   ("pack", periodic(22, 256, 800)), ("pack", periodic(23, 300, 900))])
case("pack_copies", vectors, [("pack", CP)])
case("pack_long_eight_letters", vectors, [("pack", alpha(25, 3000, b"01234567"))])
case("pack_limits", vectors, [("pack", alpha(26, 4096, b"ab")), ("pack", bytes(4097))], ["ok", "ERR"])

case("unpack_of_pack", vectors, [("unpack", lambda: cbytes("pack", A4)), ("unpack", lambda: cbytes("pack", CP)),
                                 ("unpack", lambda: cbytes("pack", periodic(10, 5, 700))),
                                 ("unpack", lambda: cbytes("pack", b"\x07" * 1000))])
case("unpack_overlap", vectors, [("unpack", b"\x00a\x8f\x01"), ("unpack", b"\x01ab\x8f\x02\x8f\x01"),
                                 ("unpack", b"\x02abc\x80\x03\x85\x06\x8f\x09"),
                                 ("unpack", b"\x04hello\x8a\x05\x00!\x82\x04")], ["ok"] * 4)
case("unpack_distances", vectors, [("unpack", b"\x00a\x80\x00"), ("unpack", b"\x00a\x80\x02"),
                                   ("unpack", b"\x80\x01"),
                                   ("unpack", literal_stream(rnd(33, 254)) + b"\x80\xff"),
                                   ("unpack", literal_stream(rnd(33, 255)) + b"\x80\xff"),
                                   ("unpack", literal_stream(rnd(33, 700)) + b"\x8f\xff\x83\xff")],
     ["ERR", "ERR", "ERR", "ERR", "ok", "ok"])
case("unpack_bad_tokens", vectors, [("unpack", b""), ("unpack", b"\x00a\x90\x01"), ("unpack", b"\x00a\xc0\x01"),
                                    ("unpack", b"\x00a\xf1\x01"), ("unpack", b"\x03abc"), ("unpack", b"\x7f"),
                                    ("unpack", b"\x00a\x81"), ("unpack", b"\x00a\x8f\x01\x00")],
     ["ok", "ERR", "ERR", "ERR", "ERR", "ERR", "ERR", "ERR"])
_FULL = b"\x00z" + b"\x8f\x01" * 455        # 1 + 455 * 18 = 8191 bytes
case("unpack_output_cap", vectors, [("unpack", _FULL + b"\x00y"), ("unpack", _FULL + b"\x01yy"),
                                    ("unpack", _FULL + b"\x80\x01"), ("unpack", _FULL[:-2] + b"\x8f\x01\x00q"),
                                    ("unpack", literal_stream(rnd(34, 8000)))],
     ["ok", "ERR", "ERR", "ok", "ok"])
case("unpack_mutated", vectors, lambda: [("unpack", m) for m in mutate(35, cbytes("pack", A4[:600]), 10)])

case("frame_small", vectors, [("frame", d) for d in (b"", b"a", rnd(27, 5), b"hello hello hello hello",
                                                     bytes(range(40)), b"\x00" * 6, b"\x00" * 7)])
case("frame_stored", vectors, [("frame", rnd(28, 400)), ("frame", rnd(36, 255)), ("frame", rnd(37, 256))])
case("frame_packed", vectors, [("frame", WK), ("frame", b"\x00" * 4096), ("frame", A4[:900])])
case("frame_limits", vectors, [("frame", alpha(38, 4096, b"ab")), ("frame", bytes(4097))], ["ok", "ERR"])

case("unframe_of_frame", vectors, [("unframe", lambda: cbytes("frame", WK)),
                                   ("unframe", lambda: cbytes("frame", rnd(28, 400))),
                                   ("unframe", lambda: cbytes("frame", b"")),
                                   ("unframe", lambda: cbytes("frame", A4[:900]))], ["ok"] * 4)
_BLK = b"K5 frames carry a check word; K5 frames carry a check word."


def _corrupt():
    fr = bytearray(cbytes("frame", _BLK))
    out = []
    for pos, x in ((len(fr) - 1, 1), (len(fr) - 2, 0x80), (0, 1), (1, 3), (2, 1), (3, 1), (6, 4)):
        m = bytearray(fr)
        m[pos] ^= x
        out.append(bytes(m))
    return out + [bytes(fr[:5]), b"", bytes(fr) + b"\x00", make_frame(_BLK, 0, cbytes("penc", _BLK) + b"\x00")]


case("unframe_corrupt", vectors, [("unframe", (lambda k=k: _corrupt()[k])) for k in range(11)], ["ERR"] * 11)
case("unframe_other_writers", vectors, [
    ("unframe", lambda: make_frame(rnd(39, 300), 1, literal_stream(cbytes("penc", rnd(39, 300))))),
    ("unframe", lambda: make_frame(b"\x00" * 500, 0, cbytes("penc", b"\x00" * 500))),
    ("unframe", lambda: make_frame(A4[:700], 1, literal_stream(cbytes("penc", A4[:700])[:300])
                                   + literal_stream(cbytes("penc", A4[:700])[300:]))),
    ("unframe", lambda: make_frame(b"abc", 1, literal_stream(cbytes("penc", b"abc")), length=4)),
], ["ok", "ok", "ok", "ERR"])
_Z = b"\x00\x00" + b"\x8f\x01" * 227       # 1 + 227 * 18 = 4087 zero bytes
case("unframe_block_limit", vectors, [
    ("unframe", lambda: make_frame(b"\x00" * 4096, 1, _Z + b"\x86\x01")),
    ("unframe", lambda: make_frame(b"\x00" * 4100, 1, _Z + b"\x8a\x01")),
    ("unframe", lambda: make_frame(b"\x00" * 4097, 0, b"\x00" * 4097)),
], ["ok", "ERR", "ERR"])
case("unframe_mutated", vectors, lambda: [("unframe", m) for m in mutate(40, cbytes("frame", A4[:600]), 10)])

shutil.rmtree(TMP, ignore_errors=True)
finish()
''',
    },
    # ==================== worker_pool ====================
    {
        "id": 'worker_pool',
        "prompt": ('jobqueue.py is a small thread pool (WorkerPool, Job) and README.md is its contract. The visible '
                   'tests (python3 -m unittest test_jobqueue) pass most of the time, but users report lost updates '
                   'of the running total, jobs that never run when the pool is shut down, result() calls that hang, '
                   'and pools that stop working after a job raised. Make jobqueue.py honour every point of README.md'
                   ' under concurrency: the reducer guarantees, failed jobs, Job.result() before and after '
                   'completion, results(), stats(), and shutdown() including a submit() that races with it. Keep the'
                   ' public API as it is. The grading runs stress tests of each guarantee with timeouts, so a hang '
                   'counts as a failure. Use only the standard library, and do not change test_jobqueue.py or '
                   'README.md.'),
        "files": {
            'README.md': r'''# jobqueue

`jobqueue.py` is a small thread pool used by our import scripts. This file is its contract;
callers rely on every point below.

```python
from jobqueue import WorkerPool

pool = WorkerPool(num_workers=4, reducer=lambda total, n: total + n, initial=0)
jobs = [pool.submit(count_rows, path) for path in paths]
pool.shutdown()            # returns when every job has run
print(pool.total())        # rows in all files
```

## WorkerPool(num_workers=4, reducer=None, initial=None)

Starts `num_workers` worker threads (`ValueError` if below 1).

### submit(fn, *args) -> Job

Accepts the call `fn(*args)` and returns its `Job`. Jobs get the ids 0, 1, 2, ... in the order
they were accepted. After `shutdown()` has been called, `submit` raises `PoolClosed` and
accepts nothing.

`submit` may be called from several threads, also while another thread calls `shutdown()`.
A `submit` that races with `shutdown()` has exactly two legal outcomes: it raises
`PoolClosed`, or it returns a job and that job runs to completion like any other accepted job.
An accepted job is never dropped.

### Running jobs

- Every accepted job runs exactly once, on one of the workers.
- A pool with one worker runs the jobs in the order they were submitted.
- A job that raises an exception is a *failed* job. Its exception is kept for `Job.result()`.
  The worker that ran it carries on with the next job: a pool never loses workers, however
  many jobs fail.

### The reducer

If a reducer is given, the value of every successful job is folded into the running total:
`total = reducer(total, value)`, starting from `initial`.

- Every successful job is folded exactly once. Failed jobs are not folded.
- Reducer calls are serialised: the pool never runs the reducer in two threads at the same
  time, and no update is lost, however long the reducer takes.
- A job is folded before it counts as finished: once `job.result()` has returned or
  `job.done()` is true, `pool.total()` includes that job.
- With one worker the values are folded in submission order.

`pool.total()` returns the running total (`initial` when there is no reducer).

### Job

- `job.id`: see `submit`.
- `job.done()`: true once the job has finished, successfully or not.
- `job.result(timeout=None)`: the value the job returned. For a failed job it raises the job's
  exception. If the job has not finished after `timeout` seconds it raises `TimeoutError`
  (`None` waits as long as it takes). It may be called before or after the job has finished,
  any number of times, from any thread, with the same outcome every time.

### results()

A list with one entry per accepted job, in submission order, whatever order the jobs finished
in: the returned value, or for a failed job its exception object. It waits for the jobs that
have not finished yet.

### stats()

A dict with the integer counters `submitted` (accepted jobs), `completed` (finished
successfully), `failed` and `pending` (accepted, not finished yet). At any time
`submitted == completed + failed + pending`; after `shutdown()` has returned, `pending` is 0.

### shutdown(wait=True)

Stops accepting jobs. Every job accepted so far still runs, including the jobs that are
waiting in the queue: shutting down never drops work.

- `wait=True` returns only when every accepted job has finished and the worker threads have
  ended.
- `wait=False` returns at once, without waiting for any job; the accepted jobs still run to
  completion in the background.
- It may be called more than once and from several threads at the same time. Every
  `wait=True` call returns only after every accepted job has finished.

## Tests

    python3 -m unittest test_jobqueue
''',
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
        self._cond = threading.Condition()
        self._done = False
        self._value = None
        self._error = None

    def done(self):
        """True once the job has finished, successfully or not."""
        return self._done

    def result(self, timeout=None):
        """The value the job returned; re-raises the exception of a failed job.

        Waits for the job if needed; raises TimeoutError when it has not finished after
        timeout seconds (None: wait as long as it takes).
        """
        with self._cond:
            finished = self._cond.wait(timeout)
        if not finished:
            raise TimeoutError(f"job {self.id} did not finish in {timeout} s")
        if self._error is not None:
            raise self._error
        return self._value

    def _finish(self, value, error):
        with self._cond:
            self._value = value
            self._error = error
            self._done = True
            self._cond.notify_all()


class WorkerPool:
    """num_workers threads that run submitted jobs.

    reducer, when given, folds the value of every successful job into a running total:
    total = reducer(total, value), starting from initial.
    """

    POLL_SECONDS = 0.05

    def __init__(self, num_workers=4, reducer=None, initial=None):
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1")
        self._reducer = reducer
        self._total = initial
        self._queue = queue.Queue()
        self._jobs = []
        self._next_id = 0
        self._completed = 0
        self._failed = 0
        self._closed = False
        self._stop = False
        self._threads = []
        for n in range(num_workers):
            thread = threading.Thread(target=self._work, name=f"jobqueue-{n}", daemon=True)
            thread.start()
            self._threads.append(thread)

    # ---- submitting ----

    def submit(self, fn, *args):
        """Queue fn(*args); returns its Job."""
        if self._closed:
            raise PoolClosed("the pool is shut down")
        job = Job(self._next_id, fn, args)
        self._next_id += 1
        self._jobs.append(job)
        self._queue.put(job)
        return job

    # ---- the worker threads ----

    def _work(self):
        while not self._stop:
            try:
                job = self._queue.get(timeout=self.POLL_SECONDS)
            except queue.Empty:
                continue
            self._run(job)

    def _run(self, job):
        try:
            value = job.fn(*job.args)
        except Exception as exc:
            self._failed += 1
            job._finish(None, exc)
            raise   # let threading's excepthook report the traceback
        if self._reducer is not None:
            self._fold(value)
        self._completed += 1
        job._finish(value, None)

    def _fold(self, value):
        current = self._total
        self._total = self._reducer(current, value)

    # ---- results ----

    def total(self):
        """The running total folded so far."""
        return self._total

    def results(self):
        """One entry per submitted job, in submission order; waits for unfinished jobs.

        The entry of a failed job is its exception object.
        """
        collected = []
        for job in list(self._jobs):
            try:
                collected.append(job.result())
            except Exception as exc:
                collected.append(exc)
        return collected

    def stats(self):
        """Counters: submitted, completed, failed, pending."""
        submitted = len(self._jobs)
        return {
            "submitted": submitted,
            "completed": self._completed,
            "failed": self._failed,
            "pending": submitted - self._completed - self._failed,
        }

    # ---- shutting down ----

    def shutdown(self, wait=True):
        """Stop accepting jobs; with wait=True return once the workers are done."""
        self._closed = True
        self._stop = True
        if wait:
            for thread in self._threads:
                thread.join()
''',
            'test_jobqueue.py': r'''import time
import unittest

from jobqueue import PoolClosed, WorkerPool


def square_after(n, delay):
    time.sleep(delay)
    return n * n


class WorkerPoolTests(unittest.TestCase):
    def test_results_come_back(self):
        pool = WorkerPool(num_workers=4)
        jobs = [pool.submit(square_after, n, 0.03 * (n + 1)) for n in range(4)]
        self.assertEqual([job.result(timeout=5) for job in jobs], [0, 1, 4, 9])
        self.assertTrue(all(job.done() for job in jobs))
        pool.shutdown()

    def test_job_ids_follow_submission(self):
        pool = WorkerPool(num_workers=2)
        jobs = [pool.submit(square_after, n, 0.01) for n in range(3)]
        self.assertEqual([job.id for job in jobs], [0, 1, 2])
        jobs[-1].result(timeout=5)
        pool.shutdown()

    def test_reducer_sums_values(self):
        pool = WorkerPool(num_workers=2, reducer=lambda total, n: total + n, initial=0)
        jobs = [pool.submit(square_after, n, 0.02 * (n + 1)) for n in range(6)]
        for job in jobs:
            job.result(timeout=5)
        self.assertEqual(pool.total(), 0 + 1 + 4 + 9 + 16 + 25)
        self.assertEqual(pool.stats(), {"submitted": 6, "completed": 6, "failed": 0, "pending": 0})
        pool.shutdown()

    def test_timeout_on_a_slow_job(self):
        pool = WorkerPool(num_workers=1)
        job = pool.submit(square_after, 3, 0.3)
        with self.assertRaises(TimeoutError):
            job.result(timeout=0.01)
        pool.shutdown()

    def test_submit_after_shutdown(self):
        pool = WorkerPool(num_workers=2)
        pool.shutdown()
        with self.assertRaises(PoolClosed):
            pool.submit(square_after, 1, 0)


if __name__ == "__main__":
    unittest.main()
''',
        },
        "unchanged": ['test_jobqueue.py', 'README.md'],
        "check": r'''PRELUDE = r"""
import json, sys, threading, time
sys.path.insert(0, ".")
from jobqueue import PoolClosed, WorkerPool

threading.excepthook = lambda args: None   # a worker that dies should not flood stderr


def wait_done(jobs, seconds=6):
    # polls done() so that this helper does not depend on Job.result()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if all(j.done() for j in jobs):
            return True
        time.sleep(0.002)
    return False


_END = time.monotonic() + 9   # one hung result() must not make every later wait of the case hang as long


def value_of(job, seconds=6):
    try:
        return job.result(timeout=min(seconds, max(0.3, _END - time.monotonic())))
    except BaseException as e:
        return [type(e).__name__, str(e)]

"""


def drive(body, timeout=12):
    return py_json(PRELUDE + body + "\nprint(json.dumps(out))\n", timeout=timeout)


def eq(got, want, what):
    assert got == want, f"{what}: got {got!r}, expected {want!r}"


def c_no_lost_updates():
    out = drive("""
def slow_add(total, value):
    time.sleep(0.001)
    return total + value

pool = WorkerPool(8, reducer=slow_add, initial=0)
jobs = [pool.submit(int, "1") for _ in range(160)]
out = [wait_done(jobs, 8), pool.total()]
""")
    eq(out[0], True, "all jobs finished")
    eq(out[1], 160, "total of 160 jobs that return 1, with a reducer that takes 1 ms")


def c_reducer_serialised():
    out = drive("""
active, overlaps, calls = [0], [0], [0]

def reducer(total, value):
    active[0] += 1
    if active[0] > 1:
        overlaps[0] += 1
    time.sleep(0.001)
    active[0] -= 1
    calls[0] += 1
    return total + value

pool = WorkerPool(6, reducer=reducer, initial=0)
jobs = [pool.submit(pow, 2, 3) for _ in range(100)]
out = [wait_done(jobs, 8), overlaps[0], calls[0], pool.total()]
""")
    eq(out[0], True, "all jobs finished")
    eq(out[1], 0, "reducer calls that overlapped another reducer call")
    eq(out[2], 100, "reducer calls")
    eq(out[3], 800, "total")


def c_result_after_done():
    out = drive("""
pool = WorkerPool(2)
job = pool.submit(lambda: 41 + 1)
finished = wait_done([job])
time.sleep(0.05)
box = []
t = threading.Thread(target=lambda: box.append(job.result()), daemon=True)
t.start()
t.join(8)
out = [finished, box, value_of(job, 5) if box else None, value_of(job, 0) if box else None]
""")
    eq(out[0], True, "job finished")
    eq(out[1], [42], "result() called after the job had finished (no timeout)")
    eq(out[2], 42, "result() again")
    eq(out[3], 42, "result(timeout=0) on a finished job")


def c_result_before_done_and_timeout():
    out = drive("""
gate = threading.Event()
pool = WorkerPool(2)
job = pool.submit(lambda: (gate.wait(6), "late")[1])
early = value_of(job, 0.2)
box = []
waiters = [threading.Thread(target=lambda: box.append(job.result()), daemon=True) for _ in range(3)]
for w in waiters:
    w.start()
time.sleep(0.2)
done_before = job.done()
gate.set()
for w in waiters:
    w.join(6)
out = [early[0] if isinstance(early, list) else early, done_before, box, job.done()]
""")
    eq(out[0], "TimeoutError", "result(timeout=0.2) on a job that is still running")
    eq(out[1], False, "done() while the job is running")
    eq(out[2], ["late"] * 3, "three threads waiting in result()")
    eq(out[3], True, "done() afterwards")


def c_failed_jobs_keep_workers():
    out = drive("""
def boom(k):
    raise KeyError("boom %d" % k)

pool = WorkerPool(3)
bad = [pool.submit(boom, k) for k in range(6)]
errors = [value_of(j, 8) for j in bad]
again = value_of(bad[0], 8)
barrier = threading.Barrier(3)

def meet(k):
    barrier.wait(6)      # passes only when three workers run at the same time
    return k

good = [pool.submit(meet, k) for k in range(3)]
out = [errors, again, [value_of(j, 8) for j in good], [j.done() for j in bad]]
""", timeout=20)
    eq(out[0], [["KeyError", repr("boom %d" % k)] for k in range(6)], "result() of failed jobs")
    eq(out[1], ["KeyError", repr("boom 0")], "result() of a failed job, second call")
    eq(out[2], [0, 1, 2], "three jobs that need all three workers, after six failed jobs")
    eq(out[3], [True] * 6, "done() of failed jobs")


def c_failed_not_folded_stats():
    out = drive("""
def job(k):
    if k % 3 == 0:
        raise ValueError("no %d" % k)
    return k

pool = WorkerPool(3, reducer=lambda total, v: total + v, initial=5)
jobs = [pool.submit(job, k) for k in range(12)]
pool.shutdown()
out = [pool.total(), pool.stats(), [j.done() for j in jobs]]
""")
    eq(out[2], [True] * 12, "done() after shutdown()")
    eq(out[0], 53, "total (failed jobs are not folded)")
    eq(out[1], {"submitted": 12, "completed": 8, "failed": 4, "pending": 0}, "stats()")


def c_fifo_one_worker():
    out = drive("""
order = []

def run(k):
    if k % 7 == 0:
        time.sleep(0.003)
    order.append(k)
    return k

pool = WorkerPool(1, reducer=lambda total, v: total + [v], initial=[])
jobs = [pool.submit(run, k) for k in range(60)]
finished = wait_done(jobs, 8)
out = [finished, order, pool.total()]
""")
    eq(out[0], True, "all jobs finished")
    eq(out[1], list(range(60)), "execution order with one worker")
    eq(out[2], list(range(60)), "folding order with one worker")


def c_shutdown_drains_queue():
    out = drive("""
ran = []

def slow(k):
    time.sleep(0.004)
    ran.append(k)
    return k

pool = WorkerPool(2)
jobs = [pool.submit(slow, k) for k in range(50)]
pool.shutdown()
at_return = [j.done() for j in jobs]
out = [at_return.count(True), sorted(ran) == list(range(50)), pool.stats()]
""")
    eq(out[0], 50, "jobs finished when shutdown() returned (50 were queued)")
    eq(out[1], True, "every job ran exactly once")
    eq(out[2], {"submitted": 50, "completed": 50, "failed": 0, "pending": 0}, "stats()")


def c_shutdown_from_several_threads():
    out = drive("""
ran = []

def slow(k):
    time.sleep(0.004)
    ran.append(k)

pool = WorkerPool(3)
jobs = [pool.submit(slow, k) for k in range(45)]
seen = []

def closer():
    pool.shutdown()
    seen.append(all(j.done() for j in jobs))

closers = [threading.Thread(target=closer, daemon=True) for _ in range(4)]
for t in closers:
    t.start()
for t in closers:
    t.join(8)
pool.shutdown()
pool.shutdown(wait=False)
pool.shutdown()
out = [seen, len(ran), [t.is_alive() for t in closers]]
""")
    eq(out[2], [False] * 4, "shutdown() calls still blocked")
    eq(out[0], [True] * 4, "every job finished when each shutdown() returned")
    eq(out[1], 45, "jobs run")


def c_submit_after_shutdown():
    out = drive("""
pool = WorkerPool(2)
job = pool.submit(lambda: 7)
pool.shutdown()
seen = []
for _ in range(2):
    try:
        pool.submit(lambda: 1)
        seen.append("accepted")
    except PoolClosed:
        seen.append("PoolClosed")
gate = threading.Event()
other = WorkerPool(1)
held = other.submit(gate.wait, 15)
other.shutdown(wait=False)
try:
    other.submit(lambda: 1)
    seen.append("accepted")
except PoolClosed:
    seen.append("PoolClosed")
gate.set()
out = [seen, job.done(), pool.stats(), value_of(held, 6), issubclass(PoolClosed, Exception)]
""")
    eq(out[0], ["PoolClosed"] * 3, "submit() after shutdown()")
    eq(out[1], True, "the job submitted before shutdown() finished")
    eq(out[2], {"submitted": 1, "completed": 1, "failed": 0, "pending": 0}, "stats(): rejected submits do not count")
    eq(out[3], True, "the job of the pool closed with wait=False")
    eq(out[4], True, "PoolClosed is an Exception")


def c_shutdown_nowait():
    out = drive("""
gate = threading.Event()
ran = []

def held(k):
    gate.wait(4)
    ran.append(k)
    return k * 10

pool = WorkerPool(2)
jobs = [pool.submit(held, k) for k in range(6)]
pool.shutdown(wait=False)     # the jobs cannot finish before gate.set(): a call that waits is seen below
pending = pool.stats()["pending"]
finished_early = sum(j.done() for j in jobs)
gate.set()
values = [value_of(j, 6) for j in jobs]
pool.shutdown()
out = [pending, finished_early, values, sorted(ran), pool.stats()]
""", timeout=20)
    eq(out[0], 6, "pending jobs right after shutdown(wait=False)")
    eq(out[1], 0, "jobs finished right after shutdown(wait=False)")
    eq(out[2], [0, 10, 20, 30, 40, 50], "results of the jobs queued at shutdown(wait=False)")
    eq(out[3], list(range(6)), "jobs run")
    eq(out[4], {"submitted": 6, "completed": 6, "failed": 0, "pending": 0}, "stats()")


def c_submit_races_shutdown():
    out = drive("""
sys.setswitchinterval(0.0002)
rounds = 150
unfinished = accepted_total = bad_stats = bad_ids = 0
errors = []
deadline = time.monotonic() + 12
done_rounds = 0
for r in range(rounds):
    if time.monotonic() > deadline:
        break
    pool = WorkerPool(2)
    lists = []

    def feeder():
        mine = []
        try:
            for k in range(2000):
                mine.append(pool.submit(int, k))
        except PoolClosed:
            pass
        except BaseException as e:
            errors.append(type(e).__name__)
        lists.append(mine)

    feeders = [threading.Thread(target=feeder, daemon=True) for _ in range(2)]
    for f in feeders:
        f.start()
    time.sleep(0.0003 * (r % 4))
    pool.shutdown()
    for f in feeders:
        f.join(6)
    jobs = [j for mine in lists for j in mine]
    accepted_total += len(jobs)
    unfinished += sum(not j.done() for j in jobs)
    stats = pool.stats()
    if stats != {"submitted": len(jobs), "completed": len(jobs), "failed": 0, "pending": 0}:
        bad_stats += 1
    if sorted(j.id for j in jobs) != list(range(len(jobs))):
        bad_ids += 1
    done_rounds += 1
out = [done_rounds >= 20, unfinished, bad_stats, bad_ids, errors[:3], accepted_total > 0]
""", timeout=30)
    eq(out[0], True, "at least 20 rounds completed in 12 s")
    eq(out[4], [], "unexpected exceptions from submit()")
    eq(out[1], 0, "accepted jobs not finished after shutdown() returned (submit racing with shutdown)")
    eq(out[2], 0, "rounds whose stats() did not add up")
    eq(out[3], 0, "rounds whose job ids were not 0..n-1")
    eq(out[5], True, "some jobs were accepted")


def c_results_order():
    out = drive("""
def work(k):
    time.sleep(0.02 * (5 - k))
    if k == 2:
        raise ValueError("two")
    return k * k

def plain(entries):
    return [[type(e).__name__, str(e)] if isinstance(e, BaseException) else e for e in entries]

pool = WorkerPool(5)
jobs = [pool.submit(work, k) for k in range(5)]
box = []
t = threading.Thread(target=lambda: box.append(plain(pool.results())), daemon=True)
t.start()
t.join(6)
t2 = threading.Thread(target=lambda: box.append(plain(pool.results())), daemon=True)
t2.start()
t2.join(4)
out = [box, [j.id for j in jobs]]
""", timeout=20)
    want = [0, 1, ["ValueError", "two"], 9, 16]
    eq(out[0], [want, want], "results() called twice (submission order, exception object for the failed job)")
    eq(out[1], [0, 1, 2, 3, 4], "job ids")


def c_stats_while_pending():
    out = drive("""
gate = threading.Event()
pool = WorkerPool(1, reducer=lambda total, v: total + v, initial=100)
first = pool.submit(lambda: 5)
finished = wait_done([first])
total_then = pool.total()
held = [pool.submit(lambda k=k: (gate.wait(6), k)[1]) for k in range(1, 4)]
time.sleep(0.05)
middle = pool.stats()
gate.set()
pool.shutdown()
out = [finished, total_then, middle, pool.stats(), pool.total(), WorkerPool(2).total()]
""")
    eq(out[0], True, "first job finished")
    eq(out[1], 105, "total() once the first job is done")
    eq(out[2], {"submitted": 4, "completed": 1, "failed": 0, "pending": 3}, "stats() while three jobs are held")
    eq(out[3], {"submitted": 4, "completed": 4, "failed": 0, "pending": 0}, "stats() after shutdown()")
    eq(out[4], 111, "total() after shutdown()")
    eq(out[5], None, "total() of a pool without reducer")


def c_folded_before_finished():
    out = drive("""
gate, entered = threading.Event(), threading.Event()

def held_add(total, value):
    entered.set()
    gate.wait(6)
    return total + value

pool = WorkerPool(1, reducer=held_add, initial=0)
job = pool.submit(lambda: 7)
in_reducer = entered.wait(6)
time.sleep(0.05)
done_during_fold = job.done()       # the reducer has not returned: the job is not folded, so not finished
early = value_of(job, 0.2)
gate.set()
value = value_of(job)
out = [in_reducer, done_during_fold, early[0] if isinstance(early, list) else early, value, pool.total()]

def slow_add(total, value):
    time.sleep(0.002)
    return total + value

pool = WorkerPool(4, reducer=slow_add, initial=0)
jobs = [pool.submit(int, "1") for _ in range(40)]
short = 0
for n, job in enumerate(jobs, start=1):
    while not job.done() and time.monotonic() < _END:
        time.sleep(0.0005)
    if pool.total() < n:      # the first n jobs are done, so the total holds at least n
        short += 1
out += [short, pool.total(), all(j.done() for j in jobs)]
""")
    eq(out[0], True, "the reducer was called")
    eq(out[1], False, "done() while the reducer is still folding the job")
    eq(out[2], "TimeoutError", "result(timeout=0.2) while the reducer is still folding the job")
    eq(out[3], 7, "result()")
    eq(out[4], 7, "total()")
    eq(out[7], True, "all jobs finished")
    eq(out[5], 0, "times total() did not yet include a job whose done() was true")
    eq(out[6], 40, "total")


def c_visible_tests():
    rc, out, err = sh([sys.executable, "-m", "unittest", "test_jobqueue"], timeout=20)
    assert rc == 0, "the visible tests fail: " + (err.strip().splitlines() or ["?"])[-1]
    assert "Ran 5 tests" in err, "the visible tests did not all run"


case("reducer_no_lost_updates", c_no_lost_updates)
case("reducer_serialised", c_reducer_serialised)
case("result_after_done", c_result_after_done)
case("result_before_done_and_timeout", c_result_before_done_and_timeout)
case("failed_jobs_keep_workers", c_failed_jobs_keep_workers)
case("failed_not_folded_stats", c_failed_not_folded_stats)
case("fifo_one_worker", c_fifo_one_worker)
case("shutdown_drains_queue", c_shutdown_drains_queue)
case("shutdown_from_several_threads", c_shutdown_from_several_threads)
case("submit_after_shutdown", c_submit_after_shutdown)
case("shutdown_nowait", c_shutdown_nowait)
case("submit_races_shutdown", c_submit_races_shutdown)
case("results_order", c_results_order)
case("stats_while_pending", c_stats_while_pending)
case("folded_before_finished", c_folded_before_finished)
case("visible_tests", c_visible_tests)
finish()
''',
    },
    # ==================== db_migrate ====================
    {
        "id": 'db_migrate',
        "prompt": ('make_v1.py builds a SQLite shop database in schema v1 (run python3 make_v1.py shop.db to get a '
                   'sample file). Write migrate.py so that python3 migrate.py PATH converts such a file in place to '
                   'schema v2 exactly as MIGRATION.md specifies: the v2 tables, constraints and index, the name / '
                   'e-mail / date / tag conversions, the merging of duplicate customers, the amounts in exact '
                   'integer cents, the status mapping and the rejected_orders side table. The sample data is only an'
                   ' example: hidden tests build other v1 files containing every kind of dirty row the document '
                   'describes, then inspect the schema, the constraints and every converted value. They also check '
                   'that no order is lost, that a second run on a migrated file changes nothing, and the exit '
                   'statuses for files that are not v1. Use only the Python standard library, and do not change '
                   'make_v1.py or MIGRATION.md.'),
        "files": {
            'MIGRATION.md': r'''# Shop database: migration from schema v1 to schema v2

`make_v1.py` shows schema v1 and builds a sample file. Write `migrate.py`:

    python3 migrate.py PATH

converts the SQLite file at PATH from v1 to v2 **in place**.

## Running rules

- The schema version is `PRAGMA user_version`: 1 for v1 files, 2 after the migration.
- `user_version` 1: migrate, exit status 0.
- `user_version` 2: the file is already migrated. Change nothing, exit status 0.
- Any other `user_version`, or PATH does not exist: print a message on stderr and
  exit with status 3. The file must not be modified, and a missing file must not
  be created.
- The whole migration runs in one transaction: if anything fails, the file is
  still the v1 file it was.
- No row may be lost: every v1 order ends up either in `orders` or in
  `rejected_orders`.
- Standard library only (`sqlite3`).

## Schema v2

After the migration the file contains exactly these tables and this index, and
nothing else (no v1 table may remain under any name):

```sql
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
```

## Conversion rules

"Whitespace" means spaces, tabs and newlines. "Trimmed" means leading and
trailing whitespace removed. A NULL text is treated as the empty string unless a
rule says otherwise.

### Customers

**E-mail.** Trimmed and lower-cased. If nothing is left, the customer gets the
placeholder `customer-<id>@invalid.example` with its own v1 id.

**Merging.** v1 has several rows for the same person. Customers whose converted
e-mails are equal are merged into ONE v2 customer:

- its `id` is the lowest v1 id of the group, and the name is taken from that row;
- `created_at` is the earliest valid date of the group;
- its tags are the union of the tags of the group;
- the orders of every member of the group belong to it.

All other customer ids are kept as they are.

**Name.** `full_name` is split into `first_name` and `last_name`:

- if it contains a comma, the text before the first comma is the last name and
  the text after it is the first name (`Hopper, Grace` is Grace Hopper);
- otherwise it is split into words at whitespace: with two or more words the
  last word is the last name and the other words are the first name; a single
  word is the first name and the last name is empty; no words leave both empty.

Both parts are trimmed and every run of whitespace inside them becomes one space.

**Date.** `created` is trimmed and accepted in two forms: `YYYY-MM-DD` (exactly
4, 2 and 2 digits) and `D/M/YYYY` (day first; day and month with one or two
digits, the year with four). It must be a real calendar date. `created_at` is
always written as `YYYY-MM-DD`. A customer without any valid date (after
merging) gets `1970-01-01`.

**Tags.** `tags` is split at commas; each piece is trimmed and lower-cased;
empty pieces are dropped; duplicates count once. Nothing else is changed inside
a tag. `tags` holds one row per distinct tag that at least one v2 customer
carries (ids are up to you), `customer_tags` one row per customer and tag.

### Orders

Each v1 order is handled by the first rule that applies:

1. `customer_id` is NULL or is not the id of a v1 customer: the order goes to
   `rejected_orders` with reason `no_customer`.
2. `total` is not a valid amount: it goes to `rejected_orders` with reason
   `bad_total`.
3. Otherwise it goes to `orders` with the same `id`, the `customer_id` of the
   v2 customer its v1 customer became, the amount in cents and the converted
   status.

`rejected_orders` keeps `id`, `customer_id`, `total` and `status` exactly as
they were stored in v1.

**Amount.** After trimming, a valid amount is one or more digits, optionally
followed by a `.` or a `,` and one or two more digits. Nothing else is valid (no
sign, no thousands separator, no exponent, no third decimal). `total_cents` is
the exact amount in cents: `12.50`, `12.5` and `12,5` are 1250, `12` is 1200,
`0.29` is 29. Amounts can be large; they must be exact all the same.

**Status.** NULL becomes `new`. Otherwise the value is trimmed and lower-cased
and mapped:

| v1 value                        | v2 status   |
|---------------------------------|-------------|
| `new`, `open`, `pending`        | `new`       |
| `paid`                          | `paid`      |
| `shipped`, `complete`, `completed` | `shipped` |
| `cancelled`, `canceled`, `void` | `cancelled` |
| anything else                   | `new`       |
''',
            'make_v1.py': r'''#!/usr/bin/env python3
"""Build a schema v1 shop database with sample data.

    python3 make_v1.py PATH

The data is a small sample of what the production file looks like, including
the kinds of dirty rows that MIGRATION.md talks about.
"""
import sqlite3
import sys

SCHEMA_V1 = """
CREATE TABLE customers (
    id        INTEGER PRIMARY KEY,
    full_name TEXT,
    email     TEXT,
    tags      TEXT,     -- comma separated
    created   TEXT      -- DD/MM/YYYY in old rows, YYYY-MM-DD in newer ones
);
CREATE TABLE orders (
    id          INTEGER PRIMARY KEY,
    customer_id INTEGER,
    total       TEXT,   -- amount as typed, e.g. 12.50
    status      TEXT
);
"""

CUSTOMERS = [
    (1, "Ada Lovelace", "ada@example.com", "vip,newsletter", "2019-03-07"),
    (2, "  Grace   Brewster Hopper ", "Grace.Hopper@Example.com ", "newsletter, VIP ,", "09/12/2018"),
    (3, "Turing, Alan", "alan@example.com", None, "23/06/2020"),
    (4, "Cher", None, "wholesale", "2021-11-30"),
    (5, "A. Lovelace", " ADA@example.com", "beta", "5/1/2019"),
    (6, "Edsger W. Dijkstra", "", "", "not a date"),
]

ORDERS = [
    (100, 1, "12.50", "paid"),
    (101, 1, "0.29", "SHIPPED"),
    (102, 2, "7,5", "complete"),
    (103, 5, "40", "new"),
    (104, 3, " 19.99 ", "Canceled"),
    (105, 9, "5.00", "paid"),
    (106, 4, "twelve", "paid"),
    (107, 6, "3.5", None),
]


def build(path):
    con = sqlite3.connect(path)
    con.executescript(SCHEMA_V1)
    con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", CUSTOMERS)
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", ORDERS)
    con.execute("PRAGMA user_version = 1")
    con.commit()
    con.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: make_v1.py PATH")
    build(sys.argv[1])
''',
        },
        "unchanged": ['make_v1.py', 'MIGRATION.md'],
        "check": r'''# hidden check of db_migrate: build v1 files, run migrate.py on them, inspect the v2 files
import shutil
import sqlite3
import tempfile

SCHEMA_V1 = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, full_name TEXT, email TEXT, tags TEXT, created TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, total TEXT, status TEXT);
"""

DIRTY_CUSTOMERS = [
    (1, "Mara Voss", "mara@shop.test", "vip,newsletter", "2019-03-07"),
    (2, "  Ilan   de la\tCruz ", "Ilan.Cruz@Shop.Test ", "newsletter, VIP ,,Early Bird", "09/12/2018"),
    (3, "Okafor,  Nkem  Ada, PhD", "nkem@shop.test", None, "23/06/2020"),
    (4, "Zed", None, "wholesale", "2021-11-30"),
    (5, "M. Voss", " MARA@shop.test", "beta, vip", "5/1/2019"),
    (6, "Petra J. Lindqvist", "", "", "not a date"),
    (7, None, "nobody@shop.test", "  ", None),
    (8, "   ", "   ", ",,", "31/02/2020"),
    (9, "Voss, Mara, Dr.", "mara@SHOP.test", "Beta,gold", "2019-01-04"),
    (10, "Bao Tran", "bao@shop.test", "wholesale,Wholesale, WHOLESALE ", "2020-02-29"),
    (11, "Quinn", "quinn@shop.test", "x", "29/02/2019"),
    (12, "Rui  Costa", "RUI@shop.test", "gold", "2022-13-01"),
    (13, "Rui Costa-Lima", "rui@shop.test", None, "1/12/2021"),
    (14, "Li, ", "li@shop.test", "newsletter", "2020-1-5"),
    (15, ", Sol", "sol@shop.test", "vip", " 2018-07-15 "),
    (16, "Ana Maria  dos Santos", "ana@shop.test", "early bird,  Early  Bird", "07/08/2017"),
]
DIRTY_ORDERS = [
    (100, 1, "12.50", "paid"),
    (101, 1, "0.29", "SHIPPED"),
    (102, 2, "7,5", "complete"),
    (103, 5, "40", "new"),
    (104, 3, " 19.99 ", "Canceled"),
    (105, 99, "5.00", "paid"),
    (106, 4, "twelve", "paid"),
    (107, 6, "3.5", None),
    (108, 9, "1.15", " Completed "),
    (109, 13, "4.35", "void"),
    (110, None, "8.00", "paid"),
    (111, 77, "oops", "weird"),
    (112, 9, "1.005", "paid"),
    (113, 10, "123456789012345.67", "pending"),
    (114, 10, "007", "OPEN"),
    (115, 11, ".5", "paid"),
    (116, 11, "5.", "paid"),
    (117, 11, "-3.00", "paid"),
    (118, 11, "1,234.50", "paid"),
    (119, 11, "", "paid"),
    (120, 11, None, "paid"),
    (121, 16, "0", "refunded"),
    (122, 16, "0.57", "cancelled"),
    (123, 7, "12 50", "paid"),
    (124, 8, "2,05", "shipped"),
    (125, 14, "1e3", "paid"),
    (126, 15, "+5", "paid"),
    (127, 12, "0,07", ""),
    (128, 2, "33.3", "PAID "),
]
CLEAN_CUSTOMERS = [
    (3, "Noor Haddad", "noor@shop.test", "gold", "2023-05-01"),
    (8, "Sam Lee", "sam@shop.test", "gold,beta", "2023-06-11"),
    (9, "Ivy Chen", "ivy@shop.test", None, "2024-01-02"),
]
CLEAN_ORDERS = [(1, 3, "10.00", "paid"), (2, 8, "2.50", "new"), (5, 8, "99.99", "shipped")]

TMP = tempfile.mkdtemp(prefix="migr-")


def build(name, customers, orders, version=1):
    path = os.path.join(TMP, name)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA_V1)
    con.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", customers)
    con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", orders)
    con.execute(f"PRAGMA user_version = {version}")
    con.commit()
    con.close()
    return path


def migrate(path):
    return sh([sys.executable, "migrate.py", path], timeout=20)


def q(path, sql, args=()):
    con = sqlite3.connect(path)
    try:
        return con.execute(sql, args).fetchall()
    finally:
        con.close()


def dump(path):
    con = sqlite3.connect(path)
    try:
        return list(con.iterdump()), con.execute("PRAGMA user_version").fetchone()[0]
    finally:
        con.close()


# run the migrations once; the cases look at the results
RUN = {}
for _name, _c, _o in (("dirty.db", DIRTY_CUSTOMERS, DIRTY_ORDERS), ("clean.db", CLEAN_CUSTOMERS, CLEAN_ORDERS),
                      ("empty.db", [], [])):
    try:
        _p = build(_name, _c, _o)
        RUN[_name] = (_p, migrate(_p))
    except BaseException as e:
        RUN[_name] = (os.path.join(TMP, _name), (None, "", f"{type(e).__name__}: {e}"))
DIRTY = RUN["dirty.db"][0]


def migrated(name="dirty.db"):
    path, (rc, out, err) = RUN[name]
    assert rc == 0, f"migrate.py exit {rc}: {(err.strip().splitlines() or ['no stderr'])[-1][:160]}"
    v = q(path, "PRAGMA user_version")[0][0]
    assert v == 2, f"user_version is {v} after the migration"
    return path


def customers():
    return {r[0]: r[1:] for r in q(migrated(), "SELECT id, first_name, last_name, email, created_at FROM customers")}


def tags_of(cid, name="dirty.db"):
    return {r[0] for r in q(migrated(name), "SELECT t.name FROM customer_tags ct JOIN tags t ON t.id = ct.tag_id "
                                            "WHERE ct.customer_id = ?", (cid,))}


def orders():
    return {r[0]: r[1:] for r in q(migrated(), "SELECT id, customer_id, total_cents, status FROM orders")}


def rejected():
    return {r[0]: r[1:] for r in q(migrated(), "SELECT id, customer_id, total, status, reason FROM rejected_orders")}


def columns(table):
    return [(r[1], r[2].upper(), r[3], r[5]) for r in q(migrated(), f"PRAGMA table_info({table})")]


def c_run_ok():
    migrated()


def c_objects_exact():
    rows = q(migrated(), "SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")
    tables = sorted(n for t, n in rows if t == "table")
    others = sorted((t, n) for t, n in rows if t != "table")
    assert tables == ["customer_tags", "customers", "orders", "rejected_orders", "tags"], tables
    assert others == [("index", "idx_orders_customer")], others


def c_customers_columns():
    assert columns("customers") == [("id", "INTEGER", 0, 1), ("first_name", "TEXT", 1, 0), ("last_name", "TEXT", 1, 0),
                                    ("email", "TEXT", 1, 0), ("created_at", "TEXT", 1, 0)], columns("customers")


def c_other_columns():
    assert columns("orders") == [("id", "INTEGER", 0, 1), ("customer_id", "INTEGER", 1, 0),
                                 ("total_cents", "INTEGER", 1, 0), ("status", "TEXT", 1, 0)], columns("orders")
    assert columns("tags") == [("id", "INTEGER", 0, 1), ("name", "TEXT", 1, 0)], columns("tags")
    assert columns("customer_tags") == [("customer_id", "INTEGER", 1, 1), ("tag_id", "INTEGER", 1, 2)], \
        columns("customer_tags")
    assert columns("rejected_orders") == [("id", "INTEGER", 0, 1), ("customer_id", "INTEGER", 0, 0),
                                          ("total", "TEXT", 0, 0), ("status", "TEXT", 0, 0),
                                          ("reason", "TEXT", 1, 0)], columns("rejected_orders")


def scratch_copy():
    path = os.path.join(TMP, "copy-%d.db" % len(os.listdir(TMP)))
    shutil.copy(migrated(), path)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def c_foreign_keys():
    fk = {(r[2], r[3], r[4], r[6]) for r in q(migrated(), "PRAGMA foreign_key_list(orders)")}
    assert fk == {("customers", "customer_id", "id", "CASCADE")}, fk
    fk = {(r[2], r[3], r[4], r[6]) for r in q(migrated(), "PRAGMA foreign_key_list(customer_tags)")}
    assert fk == {("customers", "customer_id", "id", "CASCADE"), ("tags", "tag_id", "id", "CASCADE")}, fk
    con = scratch_copy()
    try:
        assert con.execute("SELECT count(*) FROM orders WHERE customer_id = 1").fetchone()[0] > 0
        con.execute("DELETE FROM customers WHERE id = 1")
        left_o = con.execute("SELECT count(*) FROM orders WHERE customer_id = 1").fetchone()[0]
        left_t = con.execute("SELECT count(*) FROM customer_tags WHERE customer_id = 1").fetchone()[0]
        assert (left_o, left_t) == (0, 0), "deleting a customer does not cascade"
    finally:
        con.close()


def c_constraints():
    bad = [
        ("duplicate e-mail in another case", "INSERT INTO customers VALUES (900, 'a', 'b', 'BAO@Shop.Test', '2020-01-01')"),
        ("NULL first_name", "INSERT INTO customers VALUES (901, NULL, 'b', 'n1@shop.test', '2020-01-01')"),
        ("NULL created_at", "INSERT INTO customers VALUES (902, 'a', 'b', 'n2@shop.test', NULL)"),
        ("negative total", "INSERT INTO orders VALUES (900, 2, -1, 'paid')"),
        ("unknown status", "INSERT INTO orders VALUES (901, 2, 100, 'complete')"),
        ("order of a missing customer", "INSERT INTO orders VALUES (902, 5, 100, 'paid')"),
        ("NULL order customer", "INSERT INTO orders VALUES (903, NULL, 100, 'paid')"),
        ("duplicate tag name", "INSERT INTO tags (name) VALUES ('vip')"),
        ("duplicate customer tag", "INSERT INTO customer_tags SELECT customer_id, tag_id FROM customer_tags LIMIT 1"),
        ("tag link to a missing tag", "INSERT INTO customer_tags VALUES (2, 987654)"),
        ("unknown reject reason", "INSERT INTO rejected_orders VALUES (900, 1, '1', 'paid', 'other')"),
        ("NULL reject reason", "INSERT INTO rejected_orders VALUES (901, 1, '1', 'paid', NULL)"),
    ]
    con = scratch_copy()
    try:
        con.execute("INSERT INTO orders VALUES (950, 2, 0, 'new')")           # these are legal
        con.execute("INSERT INTO rejected_orders VALUES (950, NULL, NULL, NULL, 'bad_total')")
        for what, sql in bad:
            try:
                con.execute(sql)
            except sqlite3.IntegrityError:
                continue
            raise AssertionError("accepted: " + what)
    finally:
        con.close()


def c_index():
    idx = [r[1] for r in q(migrated(), "PRAGMA index_list(orders)")]
    assert "idx_orders_customer" in idx, idx
    cols = [r[2] for r in q(migrated(), "PRAGMA index_info(idx_orders_customer)")]
    assert cols == ["customer_id"], cols


def c_integrity():
    assert q(migrated(), "PRAGMA foreign_key_check") == []
    assert q(migrated(), "PRAGMA integrity_check") == [("ok",)]


def names(*ids):
    c = customers()
    return [c[i][:2] for i in ids]


def c_names_words():
    assert names(1, 2, 6, 10, 16) == [("Mara", "Voss"), ("Ilan de la", "Cruz"), ("Petra J.", "Lindqvist"),
                                      ("Bao", "Tran"), ("Ana Maria dos", "Santos")], names(1, 2, 6, 10, 16)


def c_names_comma():
    assert names(3, 14, 15) == [("Nkem Ada, PhD", "Okafor"), ("", "Li"), ("Sol", "")], names(3, 14, 15)


def c_names_single_or_empty():
    assert names(4, 11, 7, 8) == [("Zed", ""), ("Quinn", ""), ("", ""), ("", "")], names(4, 11, 7, 8)


def c_emails():
    c = customers()
    got = {i: c[i][2] for i in (1, 2, 4, 6, 7, 8, 12)}
    assert got == {1: "mara@shop.test", 2: "ilan.cruz@shop.test", 4: "customer-4@invalid.example",
                   6: "customer-6@invalid.example", 7: "nobody@shop.test", 8: "customer-8@invalid.example",
                   12: "rui@shop.test"}, got


def c_merge_ids():
    assert sorted(customers()) == [1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16], sorted(customers())


def c_merge_fields():
    c = customers()
    assert c[1] == ("Mara", "Voss", "mara@shop.test", "2019-01-04"), c[1]
    assert c[12] == ("Rui", "Costa", "rui@shop.test", "2021-12-01"), c[12]


def c_merge_tags():
    assert tags_of(1) == {"vip", "newsletter", "beta", "gold"}, tags_of(1)
    assert tags_of(12) == {"gold"}, tags_of(12)


def c_tags_table():
    got = sorted(r[0] for r in q(migrated(), "SELECT name FROM tags"))
    assert got == sorted(["vip", "newsletter", "beta", "gold", "early bird", "early  bird", "wholesale", "x"]), got


def c_customer_tags():
    got = {i: tags_of(i) for i in (2, 3, 4, 6, 7, 8, 10, 16)}
    assert got == {2: {"newsletter", "vip", "early bird"}, 3: set(), 4: {"wholesale"}, 6: set(), 7: set(), 8: set(),
                   10: {"wholesale"}, 16: {"early bird", "early  bird"}}, got
    assert q(migrated(), "SELECT count(*) FROM customer_tags")[0][0] == 15


def c_dates():
    c = customers()
    got = {i: c[i][3] for i in (2, 3, 4, 6, 7, 8, 10, 11, 14, 15, 16)}
    assert got == {2: "2018-12-09", 3: "2020-06-23", 4: "2021-11-30", 6: "1970-01-01", 7: "1970-01-01",
                   8: "1970-01-01", 10: "2020-02-29", 11: "1970-01-01", 14: "1970-01-01", 15: "2018-07-15",
                   16: "2017-08-07"}, got


CENTS = {100: 1250, 101: 29, 102: 750, 103: 4000, 104: 1999, 107: 350, 108: 115, 109: 435,
         113: 12345678901234567, 114: 700, 121: 0, 122: 57, 124: 205, 127: 7, 128: 3330}


def c_totals():
    o = orders()
    got = {i: o[i][1] for i in CENTS if i in o}
    assert got == CENTS, {i: (got.get(i), CENTS[i]) for i in CENTS if got.get(i) != CENTS[i]}
    assert all(type(v) is int for v in got.values()), "total_cents must be stored as integers"


def c_statuses():
    o = orders()
    want = {100: "paid", 101: "shipped", 102: "shipped", 103: "new", 104: "cancelled", 107: "new", 108: "shipped",
            109: "cancelled", 113: "new", 114: "new", 121: "new", 122: "cancelled", 124: "shipped", 127: "new",
            128: "paid"}
    got = {i: o[i][2] for i in want if i in o}
    assert got == want, {i: (got.get(i), want[i]) for i in want if got.get(i) != want[i]}


def c_orders_repointed():
    o = orders()
    want = {100: 1, 101: 1, 102: 2, 103: 1, 104: 3, 107: 6, 108: 1, 109: 12, 113: 10, 114: 10, 121: 16, 122: 16,
            124: 8, 127: 12, 128: 2}
    got = {i: o[i][0] for i in want if i in o}
    assert got == want, {i: (got.get(i), want[i]) for i in want if got.get(i) != want[i]}


def c_rejected_no_customer():
    r = rejected()
    got = {i: r.get(i) for i in (105, 110, 111)}
    assert got == {105: (99, "5.00", "paid", "no_customer"), 110: (None, "8.00", "paid", "no_customer"),
                   111: (77, "oops", "weird", "no_customer")}, got


def c_rejected_bad_total():
    r = rejected()
    want = {106: (4, "twelve", "paid"), 112: (9, "1.005", "paid"), 115: (11, ".5", "paid"), 116: (11, "5.", "paid"),
            117: (11, "-3.00", "paid"), 118: (11, "1,234.50", "paid"), 119: (11, "", "paid"), 120: (11, None, "paid"),
            123: (7, "12 50", "paid"), 125: (14, "1e3", "paid"), 126: (15, "+5", "paid")}
    got = {i: r.get(i) for i in want}
    assert got == {i: v + ("bad_total",) for i, v in want.items()}, \
        {i: got[i] for i in want if got[i] != want[i] + ("bad_total",)}


def c_conservation():
    o, r = set(orders()), set(rejected())
    assert not o & r, f"orders in both tables: {sorted(o & r)}"
    assert o | r == {row[0] for row in DIRTY_ORDERS}, sorted((o | r) ^ {row[0] for row in DIRTY_ORDERS})
    assert len(o) == 15 and len(r) == 14, (len(o), len(r))


def c_second_run():
    before = dump(migrated())
    rc, out, err = migrate(DIRTY)
    assert rc == 0, f"second run: exit {rc}: {err.strip()[-160:]}"
    assert dump(DIRTY) == before, "the second run changed the database"


def c_clean_db():
    path = migrated("clean.db")
    assert q(path, "SELECT * FROM customers ORDER BY id") == [
        (3, "Noor", "Haddad", "noor@shop.test", "2023-05-01"), (8, "Sam", "Lee", "sam@shop.test", "2023-06-11"),
        (9, "Ivy", "Chen", "ivy@shop.test", "2024-01-02")]
    assert q(path, "SELECT * FROM orders ORDER BY id") == [(1, 3, 1000, "paid"), (2, 8, 250, "new"),
                                                           (5, 8, 9999, "shipped")]
    assert q(path, "SELECT count(*) FROM rejected_orders") == [(0,)]
    assert sorted(r[0] for r in q(path, "SELECT name FROM tags")) == ["beta", "gold"]
    assert (tags_of(3, "clean.db"), tags_of(8, "clean.db"), tags_of(9, "clean.db")) == ({"gold"}, {"gold", "beta"}, set())


def c_empty_db():
    path = migrated("empty.db")
    for t in ("customers", "tags", "customer_tags", "orders", "rejected_orders"):
        assert q(path, f"SELECT count(*) FROM {t}") == [(0,)], t
    assert [r[1] for r in q(path, "PRAGMA index_list(orders)")] == ["idx_orders_customer"]


def c_wrong_version():
    for version in (7, 0):
        path = build(f"v{version}.db", CLEAN_CUSTOMERS, CLEAN_ORDERS, version=version)
        before = open(path, "rb").read()
        rc, out, err = migrate(path)
        assert rc == 3, f"user_version {version}: exit {rc}, expected 3"
        assert err.strip(), "no message on stderr"
        assert open(path, "rb").read() == before, f"a file with user_version {version} was modified"


def c_missing_file():
    path = os.path.join(TMP, "absent", "nothing.db")
    os.mkdir(os.path.dirname(path))
    rc, out, err = migrate(path)
    assert rc == 3, f"missing file: exit {rc}, expected 3"
    assert err.strip(), "no message on stderr"
    assert os.listdir(os.path.dirname(path)) == [], "the missing file was created"


for _fn in (c_run_ok, c_objects_exact, c_customers_columns, c_other_columns, c_foreign_keys, c_constraints, c_index,
            c_integrity, c_names_words, c_names_comma, c_names_single_or_empty, c_emails, c_merge_ids, c_merge_fields,
            c_merge_tags, c_tags_table, c_customer_tags, c_dates, c_totals, c_statuses, c_orders_repointed,
            c_rejected_no_customer, c_rejected_bad_total, c_conservation, c_second_run, c_clean_db, c_empty_db,
            c_wrong_version, c_missing_file):
    case(_fn.__name__[2:], _fn)

shutil.rmtree(TMP, ignore_errors=True)
finish()
''',
    },
    # ==================== cli_report ====================
    {
        "id": 'cli_report',
        "prompt": ('This directory holds tt, a small argparse time tracker (tt.py and the tracker/ package; '
                   "README.md describes the layout and the project's conventions). Implement the new subcommand `tt "
                   'report` exactly as the ticket docs/REPORT.md specifies: filters (--project, repeatable --tag, '
                   '--from/--to, --min-minutes), grouping with --by project|tag|day, ordering with --sort '
                   'name|total|count and --reverse, and the two output formats table and csv. Follow the existing '
                   'conventions: the default format comes from a new config key report.format registered in '
                   'tracker/config.py like the other settings, errors are raised with the exceptions of '
                   "tracker/errors.py so that they end up as 'error: ...' on stderr with the right exit code, and "
                   'dates, durations and tables go through the existing helpers. Hidden tests run the command line '
                   'as a subprocess and compare stdout, stderr and the exit code exactly, including tie order, '
                   'rounding of the share column and the error messages given in the ticket. The existing commands '
                   'must keep working (python3 -m unittest discover -s tests). Do not change tests/test_cli.py or '
                   'docs/REPORT.md.'),
        "files": {
            'README.md': r'''# tt

A small time tracker for the command line. Python 3 standard library only.

```
python3 tt.py add website 90 --date 2026-03-02 --tag design --note "landing page"
python3 tt.py list --total
python3 tt.py rm 3
python3 tt.py projects
python3 tt.py config            # effective configuration
python3 tt.py config date_format
```

Data lives in the directory named by `TT_HOME` (default `~/.tt`): `entries.json` and the optional
`config.json`. `TT_TODAY=YYYY-MM-DD` overrides today's date.

## Layout

| file | what |
|------|------|
| `tt.py` | entry point |
| `tracker/cli.py` | argument parsing, one `cmd_<name>(args, cfg)` per subcommand |
| `tracker/config.py` | `config.json`, defaults, validation |
| `tracker/models.py` | the `Entry` record, parsing of dates, minutes and tags |
| `tracker/storage.py` | reading and writing `entries.json` |
| `tracker/formatting.py` | durations, dates, tables |
| `tracker/errors.py` | exit codes and exceptions |
| `tests/test_cli.py` | tests that run the real command line |

## Conventions

- Exit codes are the constants of `tracker/errors.py`. A command reports a problem by raising one of
  the exceptions there; `main` prints `error: <message>` to stderr and nothing to stdout.
- Dates are entered as `YYYY-MM-DD` and checked with `models.parse_date`. They are shown with
  `formatting.format_date` in the configured `date_format`.
- Durations are shown with `formatting.format_duration`, tables are drawn with
  `formatting.render_table`.
- A setting is added to `DEFAULTS` in `tracker/config.py` (and to `CHOICES` if it only allows certain
  values); it then shows up in `tt config` and is validated with the rest of the file.
- Tags are case-insensitive and stored lower case.
- Run the tests with `python3 -m unittest discover -s tests`.
''',
            'docs/REPORT.md': r'''# Ticket 58: `tt report`

People keep asking how much time went where. `tt projects` only counts entries. We want a `report`
subcommand that filters the entries, groups them, sorts the groups and prints a table or CSV.

```
tt report [--project P] [--tag T]... [--from D] [--to D] [--min-minutes N]
          [--by project|tag|day] [--sort name|total|count] [--reverse] [--format table|csv]
```

Follow the conventions in README.md (exit codes and exceptions of `tracker/errors.py`, `parse_date`,
`format_date`, `format_duration`, `render_table`, settings in `tracker/config.py`). The existing commands
must keep working exactly as they do.

## Filters

An entry is in the report if it passes every filter that is given.

- `--project P`: the entry's project is exactly `P`.
- `--tag T`, may be given several times: the entry has **all** the given tags. Tags are compared the way
  they are stored (case-insensitive: `--tag OPS` matches the tag `ops`).
- `--from D`, `--to D`: the entry's date is not before `D` / not after `D` (both inclusive). Dates are
  given and checked like `tt add --date`. If both are given and `--from` is later than `--to`:
  usage error `--from must not be after --to`.
- `--min-minutes N`: the entry has at least `N` minutes. `N` is a non-negative integer written in digits;
  anything else is the usage error `--min-minutes must be a non-negative integer`.

## Groups

`--by` chooses what a group is (default `project`):

- `project`: one group per project.
- `tag`: one group per tag. An entry with several tags counts, with all its minutes, in each of them. An
  entry without tags is in the group `(untagged)`.
- `day`: one group per date.

For every group the report shows the number of entries, the total time and the share: the group's
minutes as a percentage of the minutes of all entries in the report (each entry counted once), rounded to
the nearest whole number, halves up (12.5 becomes 13). With `--by tag` the shares can add up to more
than 100.

## Order

`--sort` chooses the order of the groups (default `name`):

- `name`: by group name, ascending, plain string comparison. Days are compared as dates (chronological),
  whatever the `date_format`.
- `total`: by total minutes, largest first.
- `count`: by number of entries, largest first.

Groups that are equal in `total` or `count` are ordered by name, ascending. `--reverse` reverses the
direction of the chosen key only (name descending, smallest total first, smallest count first); equal
groups are still ordered by name, ascending.

## Output

`--format` chooses the output; without it the new setting `report.format` decides (allowed values
`table` and `csv`, default `table`). Add the setting the way the README describes, so that `tt config`
shows it and a wrong value in `config.json` is reported like a wrong value of any other setting.

**table**: drawn with `render_table`. Columns: the group (`PROJECT`, `TAG` or `DAY`), `ENTRIES`, `TIME`
(`format_duration`), `SHARE` (the percentage followed by `%`); the first column is left-aligned, the
others right-aligned. Days are shown in the configured `date_format`. The footer row is `TOTAL`, the
number of entries in the report, their total time and `100%`; every entry is counted once in it, also
with `--by tag`. If no entry passes the filters the output is the line `no entries`, as in `tt list`.

**csv**: written with the `csv` module (default quoting, lines end with `\n`). First the header
`<group>,entries,minutes,share` where `<group>` is `project`, `tag` or `day`; then one line per group
with the name, the number of entries, the minutes as a plain integer and the share as a plain integer.
Days are always ISO dates. No total line. If no entry passes the filters only the header is written.

Errors go through the usual path: `error: <message>` on stderr, nothing on stdout, exit code 2 for a bad
command line.

## Examples

With these six entries (`#id date project minutes tags`):

```
#1 2026-02-27 website  90 design
#2 2026-02-27 api      45 bug,ops
#3 2026-03-02 website  30
#4 2026-03-02 api     120 ops
#5 2026-03-03 docs     50 design,ops
#6 2026-03-03 website  30 bug
```

```
$ tt report
PROJECT  ENTRIES    TIME  SHARE
-------  -------  ------  -----
api            2  2h 45m    45%
docs           1     50m    14%
website        3  2h 30m    41%
-------  -------  ------  -----
TOTAL          6  6h 05m   100%
```

```
$ tt report --by tag --sort total
TAG         ENTRIES    TIME  SHARE
----------  -------  ------  -----
ops               3  3h 35m    59%
design            2  2h 20m    38%
bug               2  1h 15m    21%
(untagged)        1     30m     8%
----------  -------  ------  -----
TOTAL             6  6h 05m   100%
```

With `date_format` set to `eu`; the two days have the same number of entries, so they stay in date order:

```
$ tt report --by day --sort count --reverse --to 2026-03-02
DAY         ENTRIES    TIME  SHARE
----------  -------  ------  -----
27.02.2026        2  2h 15m    47%
02.03.2026        2  2h 30m    53%
----------  -------  ------  -----
TOTAL             4  4h 45m   100%
```

```
$ tt report --tag OPS --min-minutes 50 --format csv
project,entries,minutes,share
api,1,120,71
docs,1,50,29
```
''',
            'tests/test_cli.py': r'''import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def tt(self, *args, today="2026-03-10"):
        env = {**os.environ, "TT_HOME": str(self.home), "TT_TODAY": today, "PYTHONDONTWRITEBYTECODE": "1"}
        r = subprocess.run([sys.executable, str(ROOT / "tt.py"), *args], capture_output=True, text=True, env=env,
                           timeout=30)
        return r.returncode, r.stdout, r.stderr

    def config(self, data):
        (self.home / "config.json").write_text(json.dumps(data))

    def test_add_and_list(self):
        self.assertEqual(self.tt("add", "website", "90", "--date", "2026-03-02", "--tag", "Design", "--note", "landing"),
                         (0, "added #1\n", ""))
        self.assertEqual(self.tt("add", "api", "45", "--tag", "ops", "--tag", "bug"), (0, "added #2\n", ""))
        self.assertEqual(self.tt("add", "website", "125", "--date", "2026-03-01"), (0, "added #3\n", ""))
        code, out, err = self.tt("list")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out,
                         "ID  DATE        PROJECT    TIME  TAGS     NOTE\n"
                         "--  ----------  -------  ------  -------  -------\n"
                         "#3  2026-03-01  website  2h 05m\n"
                         "#1  2026-03-02  website  1h 30m  design   landing\n"
                         "#2  2026-03-10  api         45m  bug,ops\n")

    def test_list_filter_total_limit(self):
        for project, minutes, date in (("a", "30", "2026-01-05"), ("b", "60", "2026-01-06"), ("a", "15", "2026-01-07")):
            self.tt("add", project, minutes, "--date", date)
        self.config({"list": {"show_notes": False}, "date_format": "eu"})
        self.assertEqual(self.tt("list", "--project", "a", "--total")[1],
                         "ID  DATE        PROJECT  TIME  TAGS\n"
                         "--  ----------  -------  ----  ----\n"
                         "#1  05.01.2026  a         30m\n"
                         "#3  07.01.2026  a         15m\n"
                         "--  ----------  -------  ----  ----\n"
                         "                TOTAL     45m\n")
        self.assertEqual(self.tt("list", "--limit", "1")[1].splitlines()[2], "#3  07.01.2026  a         15m")
        self.assertEqual(self.tt("list", "--project", "zzz"), (0, "no entries\n", ""))

    def test_rm(self):
        self.tt("add", "a", "30")
        self.assertEqual(self.tt("rm", "7"), (3, "", "error: no entry #7\n"))
        self.assertEqual(self.tt("rm", "1"), (0, "removed #1\n", ""))
        self.assertEqual(self.tt("list"), (0, "no entries\n", ""))
        self.assertEqual(self.tt("add", "a", "30")[1], "added #2\n")

    def test_projects(self):
        for project in ("zeta", "alpha", "zeta"):
            self.tt("add", project, "10")
        self.assertEqual(self.tt("projects")[1], "PROJECT  ENTRIES\n-------  -------\nalpha          1\nzeta           2\n")

    def test_usage_errors(self):
        self.assertEqual(self.tt("add", "a", "0"), (2, "", "error: minutes must be a positive integer\n"))
        self.assertEqual(self.tt("add", "a", "10", "--date", "2026-02-30"),
                         (2, "", "error: invalid date '2026-02-30' (expected YYYY-MM-DD)\n"))
        self.assertEqual(self.tt("add", "a", "10", "--date", "5.3.2026")[0], 2)
        code, out, err = self.tt("frobnicate")
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("error: "), err)
        self.assertEqual(self.tt()[0], 2)

    def test_config(self):
        self.assertEqual(self.tt("config", "date_format"), (0, "iso\n", ""))
        self.config({"date_format": "us", "list.limit": 5, "unknown": 1})
        code, out, err = self.tt("config")
        self.assertEqual(code, 0)
        self.assertIn("date_format = us\n", out)
        self.assertIn("list.limit = 5\n", out)
        self.assertIn("list.show_notes = true\n", out)
        self.assertNotIn("unknown", out)
        self.assertEqual(self.tt("config", "colour"), (3, "", "error: unknown config key 'colour'\n"))

    def test_broken_config(self):
        self.config({"date_format": "jp"})
        self.assertEqual(self.tt("list"),
                         (5, "", "error: config: invalid value 'jp' for date_format (expected one of: iso, eu, us)\n"))
        self.config({"list": {"limit": "many"}})
        self.assertEqual(self.tt("projects"), (5, "", "error: config: list.limit must be an integer, got 'many'\n"))

    def test_broken_storage(self):
        (self.home / "entries.json").write_text("{not json")
        code, out, err = self.tt("list")
        self.assertEqual((code, out), (4, ""))
        self.assertTrue(err.startswith("error: cannot read entries.json: "), err)

    def test_default_project(self):
        self.assertEqual(self.tt("add", "-", "10"), (2, "", "error: no default_project configured\n"))
        self.config({"default_project": "inbox"})
        self.tt("add", "-", "10")
        self.assertEqual(self.tt("projects")[1].splitlines()[2], "inbox          1")


if __name__ == "__main__":
    unittest.main()
''',
            'tracker/__init__.py': r'''"""tt, a small command-line time tracker."""

__version__ = "0.4.0"
''',
            'tracker/cli.py': r'''"""The command line: one cmd_<name>(args, cfg) function per subcommand, registered in build_parser."""
import argparse
import datetime
import os
import sys

from . import __version__, config
from .errors import EXIT_OK, NotFoundError, TTError, UsageError
from .formatting import format_date, format_duration, render_table
from .models import Entry, normalize_tags, parse_date, parse_minutes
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
}

CHOICES = {
    "date_format": ("iso", "eu", "us"),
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
            'tracker/errors.py': r'''"""Exit codes and the exceptions that carry them.

Commands never print an error or call sys.exit themselves: they raise one of these, and
tracker.cli.main prints "error: <message>" to stderr and returns the exit code.
"""

EXIT_OK = 0
EXIT_USAGE = 2        # bad command line: unknown option, malformed date, value out of range
EXIT_NOT_FOUND = 3    # the thing asked for does not exist (entry id, config key)
EXIT_STORAGE = 4      # entries.json cannot be read or written
EXIT_CONFIG = 5       # config.json is unreadable or holds an invalid value


class TTError(Exception):
    exit_code = 1


class UsageError(TTError):
    exit_code = EXIT_USAGE


class NotFoundError(TTError):
    exit_code = EXIT_NOT_FOUND


class StorageError(TTError):
    exit_code = EXIT_STORAGE


class ConfigError(TTError):
    exit_code = EXIT_CONFIG
''',
            'tracker/formatting.py': r'''"""Everything that turns values into text. Commands do not format durations, dates or tables themselves."""


def format_duration(minutes: int) -> str:
    """45 -> "45m", 65 -> "1h 05m", 120 -> "2h 00m"."""
    hours, rest = divmod(minutes, 60)
    if hours:
        return f"{hours}h {rest:02d}m"
    return f"{rest}m"


def format_date(iso: str, style: str) -> str:
    """Show an ISO date in the configured date_format."""
    year, month, day = iso.split("-")
    if style == "eu":
        return f"{day}.{month}.{year}"
    if style == "us":
        return f"{month}/{day}/{year}"
    return iso


def render_table(headers, rows, align=None, footer=None) -> str:
    """A plain text table, ending with a newline.

    headers  column titles
    rows     the body, a list of rows of strings
    align    one letter per column, "l" or "r" (default: every column left)
    footer   an optional last row, set off from the body by a rule

    Columns are as wide as their widest cell and two blanks apart; a rule of dashes follows
    the header; blanks at the end of a line are dropped.
    """
    align = align or "l" * len(headers)
    cells = [list(headers)] + [list(r) for r in rows] + ([list(footer)] if footer else [])
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]

    def line(row):
        parts = [c.rjust(w) if a == "r" else c.ljust(w) for c, w, a in zip(row, widths, align)]
        return "  ".join(parts).rstrip()

    rule = "  ".join("-" * w for w in widths)
    out = [line(headers), rule] + [line(r) for r in rows]
    if footer:
        out += [rule, line(footer)]
    return "\n".join(out) + "\n"
''',
            'tracker/models.py': r'''"""The Entry record and the parsing of user input into its fields."""
from dataclasses import asdict, dataclass, field
import datetime
import re

from .errors import UsageError

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass
class Entry:
    id: int
    date: str                 # ISO, YYYY-MM-DD
    project: str
    minutes: int
    tags: list = field(default_factory=list)   # lower case, sorted, no duplicates
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def parse_date(text: str) -> str:
    """Check a date given on the command line; dates are always entered as YYYY-MM-DD."""
    if _DATE.fullmatch(text):
        try:
            datetime.date.fromisoformat(text)
            return text
        except ValueError:
            pass
    raise UsageError(f"invalid date '{text}' (expected YYYY-MM-DD)")


def parse_minutes(text: str) -> int:
    if not text.isascii() or not text.isdigit() or int(text) == 0:
        raise UsageError("minutes must be a positive integer")
    return int(text)


def normalize_tags(tags) -> list:
    """Tags are case-insensitive: stored lower case, sorted, each once."""
    return sorted({t.strip().lower() for t in tags if t.strip()})
''',
            'tracker/storage.py': r'''"""entries.json in the data directory: {"next_id": N, "entries": [...]}."""
import json

from .config import home
from .errors import StorageError
from .models import Entry

FILE = "entries.json"


def load_entries() -> tuple:
    """(entries, next_id); a missing file is an empty tracker."""
    path = home() / FILE
    if not path.exists():
        return [], 1
    try:
        data = json.loads(path.read_text())
        entries = [Entry(**record) for record in data["entries"]]
        next_id = int(data["next_id"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise StorageError(f"cannot read {FILE}: {e}")
    return entries, next_id


def save_entries(entries: list, next_id: int) -> None:
    path = home() / FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"next_id": next_id, "entries": [e.to_dict() for e in entries]}, indent=1) + "\n")
        tmp.replace(path)
    except OSError as e:
        raise StorageError(f"cannot write {FILE}: {e}")
''',
            'tt.py': r'''#!/usr/bin/env python3
"""tt: a small time tracker for the command line. See README.md."""
import sys

from tracker.cli import main

if __name__ == "__main__":
    sys.exit(main())
''',
        },
        "unchanged": ['tests/test_cli.py', 'docs/REPORT.md'],
        "check": r'''import shutil
import tempfile

#EMBED VISIBLE_TESTS tests/test_cli.py

TMP = tempfile.mkdtemp(prefix="tt-check-")
ENV = {k: v for k, v in os.environ.items() if not k.startswith("TT_")}
ENV["PYTHONDONTWRITEBYTECODE"] = "1"
_homes = [0]


def E(i, date, project, minutes, tags=(), note=""):
    return {"id": i, "date": date, "project": project, "minutes": minutes, "tags": sorted(tags), "note": note}


H = [E(1, "2026-01-30", "atlas", 95, ["client", "deep"]), E(2, "2026-01-30", "borealis", 25, ["admin"]),
     E(3, "2026-01-31", "atlas", 40), E(4, "2026-02-01", "Cobalt", 60, ["client"]),
     E(5, "2026-02-01", "atlas", 20, ["admin", "client"]), E(6, "2026-02-02", "borealis", 115, ["deep"]),
     E(7, "2026-02-10", "Cobalt", 45, ["client", "deep", "urgent"]), E(8, "2026-02-10", "delta, inc", 30),
     E(9, "2026-02-11", "borealis", 15, ["urgent"]), E(10, "2026-02-11", 'say "hi"', 40, ["admin"])]
H4 = H[:4]
HALVES = [E(1, "2026-05-01", "big", 169), E(2, "2026-05-01", "eighth", 25), E(3, "2026-05-02", "small", 5),
          E(4, "2026-05-03", "tiny", 1)]

RUNS = {
    "default": (H, {}, ["report"]),
    "project_by_day": (H, {}, ["report", "--project", "atlas", "--by", "day"]),
    "project_by_tag": (H, {}, ["report", "--project", "Cobalt", "--by", "tag"]),
    "tag_ci": (H, {}, ["report", "--tag", "CLIENT"]),
    "tags_all": (H, {}, ["report", "--tag", "client", "--tag", "Deep", "--by", "day"]),
    "range": (H, {}, ["report", "--from", "2026-01-31", "--to", "2026-02-10", "--by", "day"]),
    "from_only": (H, {}, ["report", "--from", "2026-02-10"]),
    "to_only": (H, {}, ["report", "--to", "2026-01-30"]),
    "same_day": (H, {}, ["report", "--from", "2026-02-01", "--to", "2026-02-01", "--by", "day"]),
    "min40": (H, {}, ["report", "--min-minutes", "40"]),
    "min0": (H, {}, ["report", "--min-minutes", "0", "--project", "borealis"]),
    "combined": (H, {}, ["report", "--tag", "client", "--from", "2026-02-01", "--min-minutes", "45", "--by", "tag", "--sort", "count"]),
    "combined_csv": (H, {}, ["report", "--project", "borealis", "--to", "2026-02-10", "--min-minutes", "25", "--by", "day", "--format", "csv"]),
    "by_tag": (H, {}, ["report", "--by", "tag"]),
    "by_day_eu": (H, {"date_format": "eu"}, ["report", "--by", "day"]),
    "by_day_eu_rev": (H, {"date_format": "eu"}, ["report", "--by", "day", "--sort", "name", "--reverse"]),
    "by_day_us_total": (H, {"date_format": "us"}, ["report", "--by", "day", "--sort", "total"]),
    "sort_total": (H, {}, ["report", "--sort", "total"]),
    "sort_total_rev": (H, {}, ["report", "--sort", "total", "--reverse"]),
    "sort_count_tag": (H, {}, ["report", "--by", "tag", "--sort", "count"]),
    "sort_count_tag_rev": (H, {}, ["report", "--by", "tag", "--sort", "count", "--reverse"]),
    "sort_count": (H, {}, ["report", "--sort", "count"]),
    "sort_count_rev": (H, {}, ["report", "--sort", "count", "--reverse"]),
    "sort_name_rev": (H, {}, ["report", "--reverse"]),
    "csv_project": (H, {}, ["report", "--format", "csv"]),
    "csv_day_eu": (H, {"date_format": "eu"}, ["report", "--by", "day", "--format", "csv", "--sort", "total"]),
    "csv_tag": (H, {}, ["report", "--by", "tag", "--format", "csv", "--reverse"]),
    "cfg_csv": (H, {"report": {"format": "csv"}}, ["report", "--project", "atlas"]),
    "cfg_csv_flat": (H, {"report.format": "csv"}, ["report", "--by", "tag", "--tag", "urgent"]),
    "cfg_csv_override": (H, {"report": {"format": "csv"}}, ["report", "--project", "atlas", "--format", "table"]),
    "halves": (HALVES, {}, ["report", "--sort", "total"]),
    "halves_csv": (HALVES, {}, ["report", "--by", "day", "--format", "csv"]),
    "list_total": (H4, {}, ["list", "--total"]),
}

GOLD = {
    "default": (
        "PROJECT     ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "Cobalt            2  1h 45m    22%\n"
        "atlas             3  2h 35m    32%\n"
        "borealis          3  2h 35m    32%\n"
        "delta, inc        1     30m     6%\n"
        "say \"hi\"          1     40m     8%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "project_by_day": (
        "DAY         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "2026-01-30        1  1h 35m    61%\n"
        "2026-01-31        1     40m    26%\n"
        "2026-02-01        1     20m    13%\n"
        "----------  -------  ------  -----\n"
        "TOTAL             3  2h 35m   100%\n"
    ),
    "project_by_tag": (
        "TAG     ENTRIES    TIME  SHARE\n"
        "------  -------  ------  -----\n"
        "client        2  1h 45m   100%\n"
        "deep          1     45m    43%\n"
        "urgent        1     45m    43%\n"
        "------  -------  ------  -----\n"
        "TOTAL         2  1h 45m   100%\n"
    ),
    "tag_ci": (
        "PROJECT  ENTRIES    TIME  SHARE\n"
        "-------  -------  ------  -----\n"
        "Cobalt         2  1h 45m    48%\n"
        "atlas          2  1h 55m    52%\n"
        "-------  -------  ------  -----\n"
        "TOTAL          4  3h 40m   100%\n"
    ),
    "tags_all": (
        "DAY         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "2026-01-30        1  1h 35m    68%\n"
        "2026-02-10        1     45m    32%\n"
        "----------  -------  ------  -----\n"
        "TOTAL             2  2h 20m   100%\n"
    ),
    "range": (
        "DAY         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "2026-01-31        1     40m    13%\n"
        "2026-02-01        2  1h 20m    26%\n"
        "2026-02-02        1  1h 55m    37%\n"
        "2026-02-10        2  1h 15m    24%\n"
        "----------  -------  ------  -----\n"
        "TOTAL             6  5h 10m   100%\n"
    ),
    "from_only": (
        "PROJECT     ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "Cobalt            1     45m    35%\n"
        "borealis          1     15m    12%\n"
        "delta, inc        1     30m    23%\n"
        "say \"hi\"          1     40m    31%\n"
        "----------  -------  ------  -----\n"
        "TOTAL             4  2h 10m   100%\n"
    ),
    "to_only": (
        "PROJECT   ENTRIES    TIME  SHARE\n"
        "--------  -------  ------  -----\n"
        "atlas           1  1h 35m    79%\n"
        "borealis        1     25m    21%\n"
        "--------  -------  ------  -----\n"
        "TOTAL           2  2h 00m   100%\n"
    ),
    "same_day": (
        "DAY         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "2026-02-01        2  1h 20m   100%\n"
        "----------  -------  ------  -----\n"
        "TOTAL             2  1h 20m   100%\n"
    ),
    "min40": (
        "PROJECT   ENTRIES    TIME  SHARE\n"
        "--------  -------  ------  -----\n"
        "Cobalt          2  1h 45m    27%\n"
        "atlas           2  2h 15m    34%\n"
        "borealis        1  1h 55m    29%\n"
        "say \"hi\"        1     40m    10%\n"
        "--------  -------  ------  -----\n"
        "TOTAL           6  6h 35m   100%\n"
    ),
    "min0": (
        "PROJECT   ENTRIES    TIME  SHARE\n"
        "--------  -------  ------  -----\n"
        "borealis        3  2h 35m   100%\n"
        "--------  -------  ------  -----\n"
        "TOTAL           3  2h 35m   100%\n"
    ),
    "combined": (
        "TAG     ENTRIES    TIME  SHARE\n"
        "------  -------  ------  -----\n"
        "client        2  1h 45m   100%\n"
        "deep          1     45m    43%\n"
        "urgent        1     45m    43%\n"
        "------  -------  ------  -----\n"
        "TOTAL         2  1h 45m   100%\n"
    ),
    "combined_csv": (
        "day,entries,minutes,share\n"
        "2026-01-30,1,25,18\n"
        "2026-02-02,1,115,82\n"
    ),
    "by_tag": (
        "TAG         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "(untagged)        2  1h 10m    14%\n"
        "admin             3  1h 25m    18%\n"
        "client            4  3h 40m    45%\n"
        "deep              3  4h 15m    53%\n"
        "urgent            2  1h 00m    12%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "by_day_eu": (
        "DAY         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "30.01.2026        2  2h 00m    25%\n"
        "31.01.2026        1     40m     8%\n"
        "01.02.2026        2  1h 20m    16%\n"
        "02.02.2026        1  1h 55m    24%\n"
        "10.02.2026        2  1h 15m    15%\n"
        "11.02.2026        2     55m    11%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "by_day_eu_rev": (
        "DAY         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "11.02.2026        2     55m    11%\n"
        "10.02.2026        2  1h 15m    15%\n"
        "02.02.2026        1  1h 55m    24%\n"
        "01.02.2026        2  1h 20m    16%\n"
        "31.01.2026        1     40m     8%\n"
        "30.01.2026        2  2h 00m    25%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "by_day_us_total": (
        "DAY         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "01/30/2026        2  2h 00m    25%\n"
        "02/02/2026        1  1h 55m    24%\n"
        "02/01/2026        2  1h 20m    16%\n"
        "02/10/2026        2  1h 15m    15%\n"
        "02/11/2026        2     55m    11%\n"
        "01/31/2026        1     40m     8%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "sort_total": (
        "PROJECT     ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "atlas             3  2h 35m    32%\n"
        "borealis          3  2h 35m    32%\n"
        "Cobalt            2  1h 45m    22%\n"
        "say \"hi\"          1     40m     8%\n"
        "delta, inc        1     30m     6%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "sort_total_rev": (
        "PROJECT     ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "delta, inc        1     30m     6%\n"
        "say \"hi\"          1     40m     8%\n"
        "Cobalt            2  1h 45m    22%\n"
        "atlas             3  2h 35m    32%\n"
        "borealis          3  2h 35m    32%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "sort_count_tag": (
        "TAG         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "client            4  3h 40m    45%\n"
        "admin             3  1h 25m    18%\n"
        "deep              3  4h 15m    53%\n"
        "(untagged)        2  1h 10m    14%\n"
        "urgent            2  1h 00m    12%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "sort_count_tag_rev": (
        "TAG         ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "(untagged)        2  1h 10m    14%\n"
        "urgent            2  1h 00m    12%\n"
        "admin             3  1h 25m    18%\n"
        "deep              3  4h 15m    53%\n"
        "client            4  3h 40m    45%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "sort_count": (
        "PROJECT     ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "atlas             3  2h 35m    32%\n"
        "borealis          3  2h 35m    32%\n"
        "Cobalt            2  1h 45m    22%\n"
        "delta, inc        1     30m     6%\n"
        "say \"hi\"          1     40m     8%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "sort_count_rev": (
        "PROJECT     ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "delta, inc        1     30m     6%\n"
        "say \"hi\"          1     40m     8%\n"
        "Cobalt            2  1h 45m    22%\n"
        "atlas             3  2h 35m    32%\n"
        "borealis          3  2h 35m    32%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "sort_name_rev": (
        "PROJECT     ENTRIES    TIME  SHARE\n"
        "----------  -------  ------  -----\n"
        "say \"hi\"          1     40m     8%\n"
        "delta, inc        1     30m     6%\n"
        "borealis          3  2h 35m    32%\n"
        "atlas             3  2h 35m    32%\n"
        "Cobalt            2  1h 45m    22%\n"
        "----------  -------  ------  -----\n"
        "TOTAL            10  8h 05m   100%\n"
    ),
    "csv_project": (
        "project,entries,minutes,share\n"
        "Cobalt,2,105,22\n"
        "atlas,3,155,32\n"
        "borealis,3,155,32\n"
        "\"delta, inc\",1,30,6\n"
        "\"say \"\"hi\"\"\",1,40,8\n"
    ),
    "csv_day_eu": (
        "day,entries,minutes,share\n"
        "2026-01-30,2,120,25\n"
        "2026-02-02,1,115,24\n"
        "2026-02-01,2,80,16\n"
        "2026-02-10,2,75,15\n"
        "2026-02-11,2,55,11\n"
        "2026-01-31,1,40,8\n"
    ),
    "csv_tag": (
        "tag,entries,minutes,share\n"
        "urgent,2,60,12\n"
        "deep,3,255,53\n"
        "client,4,220,45\n"
        "admin,3,85,18\n"
        "(untagged),2,70,14\n"
    ),
    "cfg_csv": (
        "project,entries,minutes,share\n"
        "atlas,3,155,100\n"
    ),
    "cfg_csv_flat": (
        "tag,entries,minutes,share\n"
        "client,1,45,75\n"
        "deep,1,45,75\n"
        "urgent,2,60,100\n"
    ),
    "cfg_csv_override": (
        "PROJECT  ENTRIES    TIME  SHARE\n"
        "-------  -------  ------  -----\n"
        "atlas          3  2h 35m   100%\n"
        "-------  -------  ------  -----\n"
        "TOTAL          3  2h 35m   100%\n"
    ),
    "halves": (
        "PROJECT  ENTRIES    TIME  SHARE\n"
        "-------  -------  ------  -----\n"
        "big            1  2h 49m    85%\n"
        "eighth         1     25m    13%\n"
        "small          1      5m     3%\n"
        "tiny           1      1m     1%\n"
        "-------  -------  ------  -----\n"
        "TOTAL          4  3h 20m   100%\n"
    ),
    "halves_csv": (
        "day,entries,minutes,share\n"
        "2026-05-01,2,194,97\n"
        "2026-05-02,1,5,3\n"
        "2026-05-03,1,1,1\n"
    ),
    "list_total": (
        "ID  DATE        PROJECT     TIME  TAGS         NOTE\n"
        "--  ----------  --------  ------  -----------  ----\n"
        "#1  2026-01-30  atlas     1h 35m  client,deep\n"
        "#2  2026-01-30  borealis     25m  admin\n"
        "#3  2026-01-31  atlas        40m\n"
        "#4  2026-02-01  Cobalt    1h 00m  client\n"
        "--  ----------  --------  ------  -----------  ----\n"
        "                TOTAL     3h 40m\n"
    ),
}


def tt(args, entries=None, config=None, raw=None):
    """Run the command line on a fresh data directory -> (exit code, stdout, stderr, entries.json text)."""
    _homes[0] += 1
    home = os.path.join(TMP, "home%d" % _homes[0])
    os.mkdir(home)
    path = os.path.join(home, "entries.json")
    if entries is not None:
        raw = json.dumps({"next_id": 50, "entries": entries})
    if raw is not None:
        with open(path, "w") as f:
            f.write(raw)
    if config is not None:
        with open(os.path.join(home, "config.json"), "w") as f:
            json.dump(config, f)
    try:   # bytes, not text: a "\r\n" line end must not be translated away
        r = subprocess.run([sys.executable, "tt.py", *args], capture_output=True, timeout=left(10), stdin=subprocess.DEVNULL,
                           env={**ENV, "TT_HOME": home, "TT_TODAY": "2026-06-01"})
    except subprocess.TimeoutExpired:
        raise AssertionError("tt %s timed out" % " ".join(args))
    rc, out, err = r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
    after = open(path).read() if os.path.exists(path) else None
    assert after == raw, "the command changed entries.json"
    return rc, out, err


def gold(*names):
    for name in names:
        data, cfg, args = RUNS[name]
        rc, out, err = tt(args, data, cfg)
        assert (rc, err) == (0, ""), "tt %s: exit %d, stderr %r" % (" ".join(args), rc, err[-150:])
        assert out == "".join(GOLD[name]), "tt %s (config %s): wrong output %r" % (" ".join(args), cfg, out[:300])


def fails(args, code, message, entries=H, config=None, raw=None):
    """message: the exact stderr line, or a prefix when it ends with '*'"""
    rc, out, err = tt(args, None if raw is not None else entries, config, raw)
    assert rc == code, "tt %s: exit %d, expected %d (stderr %r)" % (" ".join(args), rc, code, err[-150:])
    assert out == "", "tt %s: an error must print nothing on stdout, got %r" % (" ".join(args), out[:100])
    if message.endswith("*"):
        assert err.startswith(message[:-1]), "tt %s: stderr %r" % (" ".join(args), err[:200])
    else:
        assert err == message + "\n", "tt %s: stderr %r, expected %r" % (" ".join(args), err[:200], message)


def prints(args, expected, entries=H, config=None):
    rc, out, err = tt(args, entries, config)
    assert (rc, out, err) == (0, expected, ""), "tt %s: %r" % (" ".join(args), (rc, out[:200], err[:150]))


def t_visible():
    name = "test_cli_pristine_copy_for_check.py"
    with open(os.path.join("tests", name), "w") as f:
        f.write(VISIBLE_TESTS)
    try:
        rc, out, err = sh([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", name], timeout=60, env=ENV)
    finally:
        os.remove(os.path.join("tests", name))
    assert rc == 0 and "Ran 9 tests" in err, err.strip()[-300:]


def t_config_key():
    prints(["config", "report.format"], "table\n")
    prints(["config", "report.format"], "csv\n", config={"report": {"format": "csv"}})
    rc, out, err = tt(["config"], H, {})
    assert rc == 0 and "report.format = table\n" in out, out
    assert out.splitlines() == sorted(out.splitlines()), out


def t_config_invalid():
    msg = "error: config: invalid value 'xml' for report.format (expected one of: table, csv)"
    fails(["report"], 5, msg, config={"report": {"format": "xml"}})
    fails(["report", "--by", "day"], 5, msg, config={"report.format": "xml"})
    fails(["list"], 5, msg, config={"report": {"format": "xml"}})
    fails(["report"], 5, "error: config: report.format must be a string, got 3", config={"report": {"format": 3}})


def t_bad_dates():
    fails(["report", "--from", "2026-13-01"], 2, "error: invalid date '2026-13-01' (expected YYYY-MM-DD)")
    fails(["report", "--to", "1.2.2026"], 2, "error: invalid date '1.2.2026' (expected YYYY-MM-DD)")
    fails(["report", "--from", "2026-01-31", "--to", "2026-02-30"], 2, "error: invalid date '2026-02-30' (expected YYYY-MM-DD)")
    fails(["report", "--by", "day", "--format", "csv", "--from", "today"], 2, "error: invalid date 'today' (expected YYYY-MM-DD)")


def t_from_after_to():
    fails(["report", "--from", "2026-02-02", "--to", "2026-02-01"], 2, "error: --from must not be after --to")
    fails(["report", "--to", "2026-01-01", "--from", "2026-12-31", "--format", "csv"], 2, "error: --from must not be after --to")


def t_bad_min_minutes():
    for bad in ("abc", "1.5", "-5", "ten"):
        fails(["report", "--min-minutes", bad], 2, "error: --min-minutes must be a non-negative integer")


def t_bad_choices():
    fails(["report", "--by", "week"], 2, "error: *")
    fails(["report", "--sort", "size"], 2, "error: *")
    fails(["report", "--format", "xml"], 2, "error: *")
    fails(["report", "--no-such-option"], 2, "error: *")
    rc, out, err = tt(["report", "--by", "project", "--sort", "name", "--format", "table"], H)
    assert (rc, err) == (0, "") and out.startswith("PROJECT "), (rc, out[:80], err[:80])


def t_empty():
    prints(["report", "--project", "nope"], "no entries\n")
    prints(["report", "--tag", "client", "--tag", "admin", "--tag", "deep", "--by", "tag"], "no entries\n")
    prints(["report", "--project", "atlas", "--by", "tag", "--format", "csv", "--min-minutes", "500"], "tag,entries,minutes,share\n")
    prints(["report", "--from", "2027-01-01", "--by", "day"], "day,entries,minutes,share\n", config={"report": {"format": "csv"}})
    prints(["report"], "no entries\n", entries=None)
    prints(["report", "--format", "csv"], "project,entries,minutes,share\n", entries=[])


def t_broken_storage():
    fails(["report"], 4, "error: cannot read entries.json: *", raw="{not json")
    fails(["report", "--format", "csv"], 4, "error: cannot read entries.json: *", raw='{"entries": 3, "next_id": 1}')


case("visible_tests", t_visible)
case("default_report", gold, "default")
case("filter_project", gold, "project_by_day", "project_by_tag")
case("filter_tag_case_insensitive", gold, "tag_ci")
case("filter_tags_all_must_match", gold, "tags_all")
case("filter_dates_inclusive", gold, "range", "same_day")
case("filter_from_or_to_alone", gold, "from_only", "to_only")
case("filter_min_minutes", gold, "min40", "min0")
case("filters_combined", gold, "combined", "combined_csv")
case("by_tag_counts_entry_in_each_tag", gold, "by_tag")
case("by_day_uses_date_format", gold, "by_day_eu", "by_day_us_total")
case("by_day_reverse_is_chronological", gold, "by_day_eu_rev")
case("sort_total_ties_by_name", gold, "sort_total")
case("sort_total_reverse_keeps_tie_order", gold, "sort_total_rev")
case("sort_count", gold, "sort_count_tag", "sort_count")
case("sort_count_reverse_keeps_tie_order", gold, "sort_count_tag_rev", "sort_count_rev")
case("sort_name_reverse", gold, "sort_name_rev")
case("csv_project_quoting", gold, "csv_project")
case("csv_day_is_iso_and_csv_tag", gold, "csv_day_eu", "csv_tag")
case("config_sets_default_format", gold, "cfg_csv", "cfg_csv_flat", "cfg_csv_override")
case("config_key_registered", t_config_key)
case("config_invalid_value", t_config_invalid)
case("bad_dates", t_bad_dates)
case("from_after_to", t_from_after_to)
case("bad_min_minutes", t_bad_min_minutes)
case("bad_choices", t_bad_choices)
case("empty_result", t_empty)
case("share_rounds_half_up", gold, "halves", "halves_csv")
case("broken_storage", t_broken_storage)
case("list_still_works", gold, "list_total")

shutil.rmtree(TMP, ignore_errors=True)
finish()
''',
    },
    # ==================== fast_timeline ====================
    {
        "id": 'fast_timeline',
        "prompt": ('timeline.run(ops) in timeline.py answers count and heaviest queries over a batch of add / remove'
                   ' operations on weighted intervals (README.md defines every operation). It is correct but looks '
                   'at every active interval for every query, which is far too slow now. Rewrite it so that it '
                   'returns exactly the same answers and is fast: a batch of 150 000 operations with coordinates up '
                   'to 10**9 must take less than 8 times the time the original implementation (kept in reference.py)'
                   ' needs for the 15 000 operation batch of bench.py, measured on the same machine; python3 '
                   'bench.py prints both numbers. Hidden tests compare your answers with the original on many small '
                   'batches and time several large ones, including the adversarial kinds README.md describes (heavy '
                   'intervals far from the queried points, groups removed heaviest first), so the cost per operation'
                   ' must not grow with the number of active intervals. Use only the Python standard library (the '
                   'tests run without site-packages), keep the signature of run, and do not change reference.py, '
                   'test_timeline.py, bench.py or README.md.'),
        "files": {
            'README.md': r'''# timeline

`timeline.run(ops)` processes a batch of operations on a set of weighted
intervals and returns the answers of the queries.

`ops` is a list of tuples, processed in order:

| operation                       | meaning |
|---------------------------------|---------|
| `("add", id, lo, hi, weight)`   | The interval `id` becomes active. It covers every integer `t` with `lo <= t <= hi` (both ends included). |
| `("remove", id)`                | The interval `id` is no longer active. An id that is unknown or was removed before is ignored. |
| `("count", t)`                  | Answer: the number of active intervals that cover `t`. |
| `("heaviest", t)`               | Answer: the `id` of the active interval with the largest `weight` among those that cover `t`; with equal weights, the smallest `id`. `None` when no active interval covers `t`. |

`add` and `remove` give no answer. The result is the list of the answers of the
`count` and `heaviest` operations, in the order of the operations. An operation
with any other name raises `ValueError`.

What the input guarantees:

- coordinates (`lo`, `hi`, `t`) are integers from 0 to 10**9, and `lo <= hi`;
- weights are integers from 1 to 10**9;
- ids are integers; an id is added at most once in a batch (never reused, not
  even after its removal); they come in no particular order.

## Files

- `timeline.py`: the implementation in use. It is correct, but every query looks
  at every active interval, which is far too slow for the batches we get now.
- `reference.py`: a copy of that original implementation, kept as the oracle.
  Do not edit it.
- `test_timeline.py`: `python3 -m unittest test_timeline` (compares
  `timeline.run` with `reference.run`).
- `bench.py`: `python3 bench.py` times `timeline.run` on a batch of 150 000
  operations and compares it with the time limit.

## The time limit

Speed is measured relative to the machine: the limit for one batch of 150 000
operations is **8 times** the time `reference.run` needs for the 15 000
operation batch that `bench.py` builds. (The original implementation needs
about 100 times its 15 000 operation time for 150 000 operations.)

`bench.py` uses one kind of batch (random intervals, many of them long). The
batches in production are not all like that. Others have, for example,
thousands of heavy short intervals that lie far away from every point that is
queried, while only a few light intervals cover those points; or large groups
of nested intervals that are removed one by one, heaviest first, with queries
in between. The limit applies to every batch, so the cost of an operation must
not grow in proportion to the number of active intervals for any of them.

Only the standard library is available where this runs.
''',
            'bench.py': r'''#!/usr/bin/env python3
"""Time timeline.run on a large batch and compare it with the limit described in README.md.

    python3 bench.py [OPERATIONS]        (default 150000)
"""
import sys
import time

import reference
import timeline


def _rng(seed):
    state = [seed]

    def below(n):
        state[0] = (state[0] * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (state[0] >> 33) % n
    return below


def make_batch(n, seed, span=10**9, max_len=4 * 10**8, max_weight=1000):
    """A random batch: long intervals, few distinct weights, some removals of ids that are not active."""
    below, ops, live, next_id = _rng(seed), [], [], 1
    for _ in range(n):
        r = below(100)
        if r < 36:
            lo = below(span)
            ops.append(("add", next_id, lo, min(span, lo + below(max_len)), 1 + below(max_weight)))
            live.append(next_id)
            next_id += 1
        elif r < 46:
            if live and below(8):
                k = below(len(live))
                live[k], live[-1] = live[-1], live[k]
                ops.append(("remove", live.pop()))
            else:
                ops.append(("remove", 1 + below(next_id + 5)))
        elif r < 73:
            ops.append(("count", below(span + 1)))
        else:
            ops.append(("heaviest", below(span + 1)))
    return ops


def timed(fn, ops):
    start = time.perf_counter()
    result = fn(ops)
    return time.perf_counter() - start, result


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150000
    small = make_batch(15000, 4242)
    base, expected = timed(reference.run, small)
    _, got = timed(timeline.run, small)
    print(f"reference.run, 15000 operations: {base:.3f} s   (timeline.run gives the same answers: {got == expected})")
    limit = 8 * base
    took, answers = timed(timeline.run, make_batch(n, 7))
    print(f"timeline.run, {n} operations: {took:.3f} s   limit {limit:.3f} s   "
          f"{'OK' if took < limit else 'TOO SLOW'}   ({len(answers)} answers)")
    return 0 if took < limit and got == expected else 1


if __name__ == "__main__":
    sys.exit(main())
''',
            'reference.py': r'''"""The original implementation of timeline.run, kept as the oracle for tests and benchmarks.

Do not edit this file: test_timeline.py and bench.py compare timeline.run with it.
"""


def run(ops):
    """Process the operations in order and return the answers of the queries, in order."""
    active = {}          # id -> (lo, hi, weight)
    answers = []
    for op in ops:
        kind = op[0]
        if kind == "add":
            _, ident, lo, hi, weight = op
            active[ident] = (lo, hi, weight)
        elif kind == "remove":
            active.pop(op[1], None)
        elif kind == "count":
            t = op[1]
            answers.append(sum(1 for lo, hi, _ in active.values() if lo <= t <= hi))
        elif kind == "heaviest":
            t = op[1]
            best = None
            for ident, (lo, hi, weight) in active.items():
                if lo <= t <= hi:
                    if best is None or weight > best[0] or (weight == best[0] and ident < best[1]):
                        best = (weight, ident)
            answers.append(None if best is None else best[1])
        else:
            raise ValueError(f"unknown operation {kind!r}")
    return answers
''',
            'test_timeline.py': r'''import random
import unittest

import reference
import timeline


class Basics(unittest.TestCase):
    def test_count_and_heaviest(self):
        ops = [("add", 1, 0, 10, 5), ("add", 2, 5, 20, 9), ("count", 7), ("heaviest", 7), ("count", 15),
               ("heaviest", 3), ("count", 30), ("heaviest", 30)]
        self.assertEqual(timeline.run(ops), [2, 2, 1, 1, 0, None])

    def test_remove(self):
        ops = [("add", 1, 0, 10, 5), ("add", 2, 5, 20, 9), ("remove", 2), ("heaviest", 7), ("remove", 2),
               ("remove", 99), ("count", 7)]
        self.assertEqual(timeline.run(ops), [1, 1])

    def test_unknown_operation(self):
        with self.assertRaises(ValueError):
            timeline.run([("add", 1, 0, 1, 1), ("frobnicate", 3)])


class AgainstReference(unittest.TestCase):
    def test_random_batches(self):
        rnd = random.Random(2024)
        for _ in range(30):
            ops, next_id = [], 1
            for _ in range(300):
                kind = rnd.choice(["add", "add", "remove", "count", "heaviest"])
                if kind == "add":
                    lo = rnd.randrange(0, 60)
                    ops.append(("add", next_id, lo, lo + rnd.randrange(0, 25), rnd.randrange(1, 6)))
                    next_id += 1
                elif kind == "remove":
                    ops.append(("remove", rnd.randrange(1, next_id + 3)))
                else:
                    ops.append((kind, rnd.randrange(0, 90)))
            self.assertEqual(timeline.run(ops), reference.run(ops))


if __name__ == "__main__":
    unittest.main()
''',
            'timeline.py': r'''"""Timeline of weighted intervals: batch processing of add / remove / query operations.

See README.md for the exact meaning of every operation.
"""


def run(ops):
    """Process the operations in order and return the answers of the queries, in order."""
    active = {}          # id -> (lo, hi, weight)
    answers = []
    for op in ops:
        kind = op[0]
        if kind == "add":
            _, ident, lo, hi, weight = op
            active[ident] = (lo, hi, weight)
        elif kind == "remove":
            active.pop(op[1], None)
        elif kind == "count":
            t = op[1]
            answers.append(sum(1 for lo, hi, _ in active.values() if lo <= t <= hi))
        elif kind == "heaviest":
            t = op[1]
            best = None
            for ident, (lo, hi, weight) in active.items():
                if lo <= t <= hi:
                    if best is None or weight > best[0] or (weight == best[0] and ident < best[1]):
                        best = (weight, ident)
            answers.append(None if best is None else best[1])
        else:
            raise ValueError(f"unknown operation {kind!r}")
    return answers
''',
        },
        "unchanged": ['reference.py', 'test_timeline.py', 'bench.py', 'README.md'],
        "check": r'''# hidden check of fast_timeline: same answers as the original implementation, and fast on every kind of batch
import hashlib

#EMBED REFERENCE reference.py

GEN_SRC = r"""
def _rng(seed):
    state = [seed]

    def below(n):
        state[0] = (state[0] * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return (state[0] >> 33) % n
    return below


def gen_uniform(n, seed, span=10**9, max_len=4 * 10**8, max_weight=1000):
    below, ops, live, next_id = _rng(seed), [], [], 1
    for _ in range(n):
        r = below(100)
        if r < 36:
            lo = below(span)
            ops.append(("add", next_id, lo, min(span, lo + below(max_len)), 1 + below(max_weight)))
            live.append(next_id)
            next_id += 1
        elif r < 46:
            if live and below(8):
                k = below(len(live))
                live[k], live[-1] = live[-1], live[k]
                ops.append(("remove", live.pop()))
            else:
                ops.append(("remove", 1 + below(next_id + 5)))     # maybe unknown, maybe removed before
        elif r < 73:
            ops.append(("count", below(span + 1)))
        else:
            ops.append(("heaviest", below(span + 1)))
    return ops


def gen_far_heavy(n, seed):
    below, ops, heavy, light, next_id = _rng(seed), [], [], [], 1
    for k in range(n):
        r = below(100)
        if k < n * 3 // 10 or r < 8:
            base = below(3 * 10**8) if below(2) else 7 * 10**8 + below(3 * 10**8)
            ops.append(("add", next_id, base, base + below(2000), 10**6 + below(10**9 - 10**6)))
            heavy.append(next_id)
            next_id += 1
        elif r < 14:
            lo = 32 * 10**7 + below(18 * 10**7)
            ops.append(("add", next_id, lo, 5 * 10**8 + below(18 * 10**7), 1 + below(40)))
            light.append(next_id)
            next_id += 1
        elif r < 20:
            pool = heavy if below(3) else light
            if pool:
                j = below(len(pool))
                pool[j], pool[-1] = pool[-1], pool[j]
                ops.append(("remove", pool.pop()))
            else:
                ops.append(("remove", next_id + 7))
        else:
            where = below(10)
            t = 32 * 10**7 + below(36 * 10**7) if where < 8 else below(10**9 + 1)
            ops.append(("count" if r < 58 else "heaviest", t))
    return ops


def gen_waves(n, seed, background=60000, wave=1500):
    below, ops, next_id = _rng(seed), [], 1
    for _ in range(background):
        base = below(4 * 10**8)
        ops.append(("add", next_id, base, base + below(5000), 1 + below(10**9)))
        next_id += 1
    center = 8 * 10**8
    while len(ops) < n:
        members = []
        for _ in range(wave):
            radius = 1000 + below(10**7)
            weight = 1 + below(10**4)
            ops.append(("add", next_id, center - radius, center + radius, weight))
            members.append((-weight, next_id))
            next_id += 1
        members.sort()
        for _, ident in members:
            ops.append(("heaviest", center - 500 + below(1001)))
            ops.append(("remove", ident))
            if below(3) == 0:
                ops.append(("count", center - 2000 + below(4001)))
    return ops[:n]
"""

exec(GEN_SRC)
_ns = {}
exec(REFERENCE, _ns)
ref_run = _ns["run"]

FACTOR = 8.0            # limit for a large batch = FACTOR x (time of the original on the calibration batch)
CALIBRATION = "gen_uniform(15000, 4242)"
LARGE = {
    "uniform": ("gen_uniform(150000, 7)", "383f45639792407dbf22c9b16ddb2bf68cfc991af2ab1bb9781fbcba77bbaabf"),
    "far_heavy": ("gen_far_heavy(150000, 7)", "6b5c1f2ad94cc7bfd43051bb0ade3b0c8304d117e87e3e4c043d13cc43069313"),
    "waves": ("gen_waves(150000, 7)", "7b216fcc9ec3bd0e4c5064b60951c20e039105a9ac6faacce24bdb4f03b50422"),
    "dense": ("gen_uniform(150000, 8, span=10**6, max_len=10**6, max_weight=5)",
              "c615203a2e7d6f152131b063db7bc1033642096c3b19cd39c3fe7a723c9fd7bd"),
}

DRIVER_SMALL = r"""
import json, sys
ops = [tuple(op) for op in json.load(sys.stdin)]
import timeline
try:
    print(json.dumps({"answers": timeline.run(ops)}))
except ValueError:
    print(json.dumps({"error": "ValueError"}))
"""

DRIVER_TIMED = GEN_SRC + r"""
import hashlib, json, sys, time
ops = eval(sys.argv[1])
import timeline
start = time.perf_counter()
answers = timeline.run(ops)
took = time.perf_counter() - start
print(json.dumps([took, hashlib.sha256(json.dumps(answers).encode()).hexdigest()]))
"""


def agent_run(ops):
    # -S: no site-packages (standard library only, as README.md says)
    rc, out, err = sh([sys.executable, "-S", "-c", DRIVER_SMALL], timeout=15, stdin_text=json.dumps(ops))
    assert rc == 0, "timeline.run failed: " + (err.strip().splitlines() or ["no stderr"])[-1][:200]
    return json.loads(out.strip().splitlines()[-1])


def same_as_reference(ops):
    ops = ops() if callable(ops) else ops
    want = ref_run(list(ops))
    got = agent_run(ops)
    assert "answers" in got, "raised ValueError on a valid batch"
    got = got["answers"]
    assert len(got) == len(want), f"{len(got)} answers, expected {len(want)}"
    for k, (g, w) in enumerate(zip(got, want)):
        assert g == w, f"answer {k}: got {g!r}, the original gives {w!r}"


def shuffled_ids():
    ops = gen_uniform(1000, 18, span=1000, max_len=400, max_weight=4)
    return [(op[0], (op[1] * 7919) % 100003 + 10**12) + tuple(op[2:]) if op[0] in ("add", "remove") else op
            for op in ops]


def unknown_operation():
    for ops in ([("frobnicate", 3)], [("add", 1, 0, 5, 2), ("count", 3), ("drop", 1), ("count", 3)]):
        got = agent_run(ops)
        assert got == {"error": "ValueError"}, f"no ValueError for an unknown operation: {str(got)[:80]}"


_TIMED = {}


def timed(name):
    """(time limit, seconds or None, digest ok) of one large batch; measured once, right after a calibration run."""
    if name not in _TIMED:
        expr, digest = LARGE[name]
        calib_ops = eval(CALIBRATION)
        start = time.perf_counter()
        ref_run(calib_ops)
        limit = FACTOR * (time.perf_counter() - start)
        try:
            rc, out, err = sh([sys.executable, "-S", "-c", DRIVER_TIMED, expr], timeout=1.1 * limit + 2)
            if rc != 0:
                _TIMED[name] = (limit, None, "timeline.run failed: " + (err.strip().splitlines() or ["?"])[-1][:160])
            else:
                took, got = json.loads(out.strip().splitlines()[-1])
                _TIMED[name] = (limit, took, None if got == digest else "wrong answers on the large batch")
        except AssertionError:
            _TIMED[name] = (limit, None, f"killed: not finished shortly after the limit of {limit:.2f} s")
    return _TIMED[name]


def large_answers(name):
    limit, took, problem = timed(name)
    assert problem is None, problem


def large_time(name):
    limit, took, problem = timed(name)
    assert problem is None, problem
    assert took < limit, f"{took:.2f} s, the limit is {limit:.2f} s"


SMALL = [
    ("tiny_coordinates", lambda: gen_uniform(500, 11, span=30, max_len=12, max_weight=3)),
    ("two_weights", lambda: gen_uniform(800, 12, span=200, max_len=150, max_weight=2)),
    ("default_mix", lambda: gen_uniform(1500, 13)),
    ("full_range", lambda: gen_uniform(1200, 14, span=10**9, max_len=10**9, max_weight=10**9)),
    ("far_heavy_small", lambda: gen_far_heavy(1500, 15)),
    ("waves_small", lambda: gen_waves(1500, 16, background=200, wave=100)),
    ("all_ties", lambda: gen_uniform(1000, 17, span=5, max_len=3, max_weight=1)),
    ("ids_in_no_order", shuffled_ids),
]
EDGE = [
    ("closed_bounds", [("add", 4, 5, 10, 3), ("count", 5), ("count", 10), ("count", 4), ("count", 11),
                       ("heaviest", 5), ("heaviest", 10), ("heaviest", 4), ("heaviest", 11)]),
    ("ties_smallest_id", [("add", 9, 0, 10, 7), ("add", 3, 2, 8, 7), ("add", 7, 1, 9, 7), ("add", 1, 0, 10, 6),
                          ("heaviest", 5), ("remove", 3), ("heaviest", 5), ("heaviest", 0), ("remove", 9),
                          ("heaviest", 0), ("heaviest", 1), ("count", 5)]),
    ("removals", [("remove", 5), ("add", 5, 0, 9, 4), ("add", 6, 3, 6, 8), ("count", 4), ("remove", 6), ("remove", 6),
                  ("heaviest", 4), ("count", 4), ("remove", 12345), ("remove", 5), ("count", 4), ("heaviest", 4),
                  ("add", 8, 4, 4, 1), ("heaviest", 4), ("count", 4)]),
    ("empty_and_queries_only", [("count", 0), ("heaviest", 0), ("count", 10**9), ("heaviest", 10**9)]),
    ("point_intervals_and_extremes", [("add", 1, 0, 0, 5), ("add", 2, 10**9, 10**9, 5), ("add", 3, 0, 10**9, 1),
                                      ("add", 4, 7, 7, 10**9), ("heaviest", 0), ("heaviest", 10**9), ("count", 0),
                                      ("count", 10**9), ("heaviest", 7), ("count", 7), ("heaviest", 6), ("count", 8),
                                      ("remove", 3), ("heaviest", 6), ("count", 0)]),
]

case("empty_batch", same_as_reference, [])
for _name, _ops in EDGE + SMALL:
    case(_name, same_as_reference, _ops)
case("unknown_operation", unknown_operation)
for _name in LARGE:
    case("large_" + _name + "_answers", large_answers, _name)
    case("large_" + _name + "_time", large_time, _name)

finish()
''',
    },
    # ==================== config_parser ====================
    {
        "id": 'config_parser',
        "prompt": ('Write kcf.py, a parser for the KCF configuration format specified in FORMAT.md, with parse(text)'
                   ' returning the document as nested dicts and the exception class ParseError(line, col, message) '
                   'exactly as the specification describes. Use only the Python 3 standard library. test_examples.py'
                   ' holds the examples of the specification (python3 -m unittest test_examples.py). The grading '
                   'parses more than a hundred further documents: the valid ones are compared with the exact '
                   'expected values and types (int, float, bool, None, str, list, dict), the malformed ones (more '
                   'than half of the cases) must raise ParseError with exactly the line, the column and the message '
                   'the specification defines for the first problem. Do not change FORMAT.md or test_examples.py.'),
        "files": {
            'FORMAT.md': r'''# KCF configuration format

`kcf.py` must provide:

- `parse(text: str) -> dict`: the parsed document, or a `ParseError` for the first problem.
- `class ParseError(Exception)` built as `ParseError(line, col, message)`, with the attributes
  `line` and `col` (ints, both counted from 1) and `message` (str). `str(error)` is
  `"LINE:COL: MESSAGE"`, for example `3:7: invalid value`.

The messages are exactly the ones quoted in this document:
`invalid key`, `expected '='`, `missing value`, `invalid value`, `unexpected character`,
`unterminated string`, `invalid escape`, `unterminated list`, `expected ',' or ']'`,
`invalid section name`, `duplicate key`, `duplicate section`.

## 1. Lines, columns, whitespace

- The text is a sequence of lines separated by `\n`. A `\r` directly before a `\n` is part of the
  line break: it does not belong to the line and is never counted. The last line need not end with
  a line break.
- `line` is the number of the line (first line: 1). `col` is the position of a character within
  its line (first character: 1); every character counts as one column, a tab too, and so does any
  non-ASCII character.
- The *end-of-line position* of a line is its number of characters plus 1.
- *Whitespace* means space and tab only.

## 2. Document structure

Outside of multi-line values, every line is one of:

1. blank (empty or only whitespace): ignored;
2. a comment line (optional whitespace, then `#` and anything): ignored;
3. a section header (section 3);
4. an entry `key = value` (section 4).

Headers and entries may be preceded by whitespace. If the first character after that whitespace
is not `[`, not `#` and cannot start a name, the error is `invalid key` at that character.

A *name* is `[A-Za-z_][A-Za-z0-9_-]*`.

The result of `parse` is a dict. Entries before the first header go into that top-level dict.
The empty document gives `{}`.

## 3. Section headers

```
[server]
[server.tls]      # nested: {"server": {"tls": {...}}}
```

A header is `[`, one or more names separated by `.`, then `]`. No whitespace is allowed between the
brackets. After the `]` only whitespace and a comment may follow on the line.

- Inside the brackets, the first character that cannot continue a valid header (a space, a `]`
  where a name must start, a second `.` in a row, ...) is the error `invalid section name` at that
  character. If the line ends before the `]`, it is `invalid section name` at the end-of-line position.
- After the `]`, a character that is neither whitespace nor the `#` of a comment is the error
  `unexpected character` at that character.

The header selects the table (a nested dict) that receives the entries which follow it, until the
next header. `[a.b]` creates the dict `a` if it does not exist yet and the dict `b` inside it. A
header without entries gives an empty dict.

- The same full path may be opened by a header only once. Opening it again is the error
  `duplicate section`.
- A header may open a table that so far exists only because a longer path created it: `[a.b]`
  followed later by `[a]` is fine (and then `[a]` may not be opened a second time).
- If any name along the path, the last one included, is already defined as a value by an entry,
  the error is `duplicate section`.

`duplicate section` is reported at the `[` of the offending header.

## 4. Entries

```
key = value        # comment
```

An entry is a name (the key), `=`, and a value. Whitespace may surround the `=`. After the value
only whitespace and a comment may follow on the line where the value ends; any other character
there is the error `unexpected character` at that character.

- The key is the longest run of name characters. After it and optional whitespace there must be
  `=`; otherwise the error is `expected '='` at the character found instead, or at the end-of-line
  position if the line ends there.
- After the `=` and optional whitespace the value must start on the same line. If the line ends
  there, or a `#` is found there, the error is `missing value` at that position (the end-of-line
  position, or the `#`).
- A key that is already defined in the current table, as a value or as a nested table, is the error
  `duplicate key`, reported at the first character of the key.

## 5. Values

The first character of a value decides its kind.

### 5.1 Bare tokens: booleans, null, numbers

If the value does not start with `"`, `'` or `[`, it is a bare token: the longest run of characters
up to, not including, the first whitespace, `#`, `,`, `]` or the end of the line. The token must be
exactly one of the following, otherwise the error is `invalid value` at the first character of the
token (an empty token, for example a `,` where a value should start, is the same error at that
character).

| token                       | value            |
|-----------------------------|------------------|
| `true`, `false`             | bool             |
| `null`                      | `None`           |
| decimal integer             | `int`            |
| hexadecimal integer         | `int`            |
| float                       | `float`          |

- Decimal integer: an optional sign (`+` or `-`), then either `0` or a non-zero digit followed by
  any number of digits. A single `_` may stand between two digits (`1_000_000`). Leading zeros are
  not allowed (`007` and `0_1` are invalid), nor is `1__0`, `_1` or `1_`.
- Hexadecimal integer: an optional sign, `0x` (lower-case `x`), then one or more hex digits in
  either case; a single `_` may stand between two hex digits. `-0xff` is `-255`.
- Float: an optional sign, an integer part (`0`, or a non-zero digit followed by digits), then a
  fraction (`.` and one or more digits), or an exponent (`e` or `E`, an optional sign, one or more
  digits), or a fraction followed by an exponent. No `_` anywhere in a float. `1e3` is the float
  `1000.0`; `1.`, `.5` and `01.5` are invalid.
- Tokens are case-sensitive: `True`, `NULL`, `0X1F` are invalid.

### 5.2 Basic strings

`"..."` on one line. The string ends at the next `"` that is not part of an escape. Escapes:

| escape   | character                                   |
|----------|---------------------------------------------|
| `\"`     | `"`                                         |
| `\\`     | `\`                                         |
| `\n`     | line feed                                   |
| `\t`     | tab                                         |
| `\r`     | carriage return                             |
| `\uXXXX` | the code point with these four hex digits   |

- A backslash followed by anything else (also by fewer than four hex digits after `\u`, or by the
  end of the line) is the error `invalid escape` at the backslash.
- If the line ends before the closing `"`, the error is `unterminated string` at the opening `"`.
- The string is scanned left to right, and the first problem met is the one reported.

### 5.3 Literal strings

`'...'` on one line: everything up to the next `'` is taken as it is; there are no escapes. If the
line ends first: `unterminated string` at the opening `'`.

### 5.4 Multi-line strings

A value that starts with three double quotes is a multi-line string. It ends at the next three
consecutive double quotes that are not escaped, which may be on a later line.

- If the opening `"""` is immediately followed by the end of the line, that first line break is
  not part of the value.
- Every other line break inside the string is part of the value, always as a single `\n` (also
  when the text uses `\r\n`).
- The escapes of basic strings apply. In addition, a backslash that is the last character of a
  line is a line continuation: the backslash, the line break and the whitespace at the start of the
  next line are dropped.
- An invalid escape is the error `invalid escape` at the backslash (with the line it is on).
- If the text ends before the closing quotes, the error is `unterminated string` at the first
  quote of the opening `"""`.
- After the closing `"""` the rest of that line follows the usual rules (section 4, or the rules
  of the enclosing list).

`""` not followed by a third quote is an empty basic string.

### 5.5 Lists

`[`, zero or more values separated by `,`, then `]`. A trailing comma after the last value is
allowed. The values may be of any kind, also lists and multi-line strings. A list gives a Python
`list`.

Inside a list, before a value, before a `,` and before the `]`, there may be whitespace, line
breaks and comments (a `#` up to the end of its line).

- Where a value or the closing `]` is expected, the rules for values apply (so a `,` there is
  `invalid value` at that comma).
- After a value, the next character that is not whitespace, a line break or part of a comment must
  be `,` or `]`; otherwise the error is `expected ',' or ']'` at that character.
- If the text ends inside a list, the error is `unterminated list` at the `[` of the innermost
  list that is still open.

## 6. Which error is reported

`parse` reads the text from the start and raises for the first problem it meets, in reading
order. There is one rule about ordering that reading order does not settle: the two duplicate
checks (`duplicate key`, `duplicate section`) are made only after the whole header or entry,
including the rest of the line on which it ends, has been read without error. So

```
a = 1
a = 2 oops
```

is `2:7: unexpected character`, not a duplicate key.

## 7. Examples

```
# service settings
name = "edge-1"
retries = 3
[limits]
rate = 1.5e3
tags = ["a", 'b',
        true]      # a list may span lines
[limits.burst]
note = """
two
lines"""
```

gives

```
{"name": "edge-1", "retries": 3,
 "limits": {"rate": 1500.0, "tags": ["a", "b", True], "burst": {"note": "two\nlines"}}}
```

| text                         | error                              |
|------------------------------|------------------------------------|
| `port 80`                    | `1:6: expected '='`                |
| `port = 080`                 | `1:8: invalid value`               |
| `name = "edge`               | `1:8: unterminated string`         |
| `tags = [1 2]`               | `1:11: expected ',' or ']'`        |
| `[limits.]`                  | `1:9: invalid section name`        |
''',
            'test_examples.py': r'''"""The examples of FORMAT.md section 7: python3 -m unittest test_examples.py"""
import unittest

from kcf import ParseError, parse

DOC = (
    '# service settings\n'
    'name = "edge-1"\n'
    'retries = 3\n'
    '[limits]\n'
    'rate = 1.5e3\n'
    'tags = ["a", \'b\',\n'
    '        true]      # a list may span lines\n'
    '[limits.burst]\n'
    'note = """\n'
    'two\n'
    'lines"""\n')


class Examples(unittest.TestCase):
    def test_document(self):
        self.assertEqual(parse(DOC), {
            "name": "edge-1", "retries": 3,
            "limits": {"rate": 1500.0, "tags": ["a", "b", True], "burst": {"note": "two\nlines"}}})

    def test_errors(self):
        for text, line, col, message in [
                ("port 80", 1, 6, "expected '='"),
                ("port = 080", 1, 8, "invalid value"),
                ('name = "edge', 1, 8, "unterminated string"),
                ("tags = [1 2]", 1, 11, "expected ',' or ']'"),
                ("[limits.]", 1, 9, "invalid section name"),
                ("a = 1\na = 2 oops\n", 2, 7, "unexpected character")]:
            with self.subTest(text=text):
                with self.assertRaises(ParseError) as caught:
                    parse(text)
                e = caught.exception
                self.assertEqual((e.line, e.col, e.message), (line, col, message))
                self.assertEqual(str(e), "%d:%d: %s" % (line, col, message))


if __name__ == "__main__":
    unittest.main()
''',
        },
        "unchanged": ['FORMAT.md', 'test_examples.py'],
        "check": r'''DRIVER = r"""
import json, sys
import kcf
out = []
for text in json.loads(sys.argv[1]):
    try:
        out.append({"ok": kcf.parse(text)})
    except kcf.ParseError as e:
        out.append({"err": [e.line, e.col, e.message], "str": str(e)})
print(json.dumps(out, sort_keys=True))
"""


def norm(v):
    return json.dumps(v, sort_keys=True)


def group(pairs):
    """pairs: (text, expected); expected is a dict (the parsed document) or (line, col, message)"""
    got = py_json(DRIVER, timeout=10, args=[json.dumps([t for t, _ in pairs])])
    assert len(got) == len(pairs), "driver returned %d results" % len(got)
    for (text, want), g in zip(pairs, got):
        if isinstance(want, dict):
            assert "ok" in g, "%r: expected a document, got error %r" % (text[:60], g.get("err"))
            assert norm(g["ok"]) == norm(want), "%r: expected %s, got %s" % (text[:60], norm(want)[:120], norm(g["ok"])[:120])
        else:
            assert "err" in g, "%r: expected error %r, got a document" % (text[:60], want)
            assert g["err"] == list(want), "%r: expected %r, got %r" % (text[:60], want, tuple(g["err"]))
            assert g["str"] == "%d:%d: %s" % want, "str(error) is %r" % g["str"]


def ok(name, text, want):
    case(name, group, [(text, want)])


def bad(name, text, line, col, message):
    case(name, group, [(text, (line, col, message))])


def bad_all(name, message, items):
    case(name, group, [(text, (line, col, message)) for text, line, col in items])


# ---- valid documents ----
ok("empty", "", {})
ok("comments_and_blanks", "# c\n\n   \n\t# x\n", {})
ok("scalars", 'name = "kcf"\ncount = 42\nneg = -7\nratio = 0.5\non = true\noff = false\nnothing = null\n',
   {"name": "kcf", "count": 42, "neg": -7, "ratio": 0.5, "on": True, "off": False, "nothing": None})
ok("integers", "a = 1_000_000\nb = +5\nc = -0\nd = 0x1F\ne = -0xff\nf = 0xDead_Beef\ng = 0\nh = 1_2_3\n",
   {"a": 1000000, "b": 5, "c": 0, "d": 31, "e": -255, "f": 3735928559, "g": 0, "h": 123})
ok("floats", "a = 1.0\nb = -0.25\nc = 1e3\nd = 6.02E+23\ne = 5e-1\nf = +10.50\ng = 0.0\nh = 2.5e2\n",
   {"a": 1.0, "b": -0.25, "c": 1000.0, "d": 6.02e23, "e": 0.5, "f": 10.5, "g": 0.0, "h": 250.0})
ok("string_escapes", r's = "tab\there \"q\" back\\slash \u0041\u00e9 nl\n cr\r."' + "\n",
   {"s": 'tab\there "q" back\\slash A\u00e9 nl\n cr\r.'})
ok("literal_strings", "p = 'C:\\temp\\new \"x\" # not comment'\nq = 'a\\'\nr = ''\n",
   {"p": 'C:\\temp\\new "x" # not comment', "q": "a\\", "r": ""})
ok("comments_after_values", 'a = 1 # one\nb = "x # y" # real\nc = [1, 2] # l\nd = \'q\'#c\ne = 5#c\nf = true# c\n',
   {"a": 1, "b": "x # y", "c": [1, 2], "d": "q", "e": 5, "f": True})
ok("spacing", '  key   =   "v"   \n\tk2=1\nk3 =2\nk4= 3\t\n',
   {"key": "v", "k2": 1, "k3": 2, "k4": 3})
ok("sections", 'top = 1\n[server]\nhost = "h"\nport = 80\n[server.tls]\nenabled = true\n[client]\n',
   {"top": 1, "server": {"host": "h", "port": 80, "tls": {"enabled": True}}, "client": {}})
ok("implicit_parent_opened_later", "[a.b.c]\nx = 1\n[a]\ny = 2\n[a.b]\nz = 3\n",
   {"a": {"b": {"c": {"x": 1}, "z": 3}, "y": 2}})
ok("header_spacing_comment", "  [sec]   # c\n  k = 1\n[other]#c\n", {"sec": {"k": 1}, "other": {}})
ok("name_characters", "[my-app_2.x-1]\n_k-9 = 1\nA_ = 2\n", {"my-app_2": {"x-1": {"_k-9": 1, "A_": 2}}})
ok("lists_one_line", 'a = []\nb = [1, 2, 3]\nc = ["x", \'y\', true, null, 1.5]\nd = [1,2,]\ne = [[1, 2], [], [[3]]]\nf = [ 1 , 2 ]\ng = [ ]\n',
   {"a": [], "b": [1, 2, 3], "c": ["x", "y", True, None, 1.5], "d": [1, 2], "e": [[1, 2], [], [[3]]], "f": [1, 2], "g": []})
ok("list_many_lines", "ports = [\n  80,   # http\n  443,\n  # none\n\n  8080\n]\nafter = 1\n",
   {"ports": [80, 443, 8080], "after": 1})
ok("list_nested_lines", "m = [1,\n     2, [3,\n  4]] # done\nn = [\n]\n", {"m": [1, 2, [3, 4]], "n": []})
ok("list_tight_tokens", "l = [true,false,null,-1,0x10,1e2]\n", {"l": [True, False, None, -1, 16, 100.0]})
ok("list_tricky_strings", 'l = ["a,b", "]", [\'[\', "#"], "x" # c\n , "y"]\n', {"l": ["a,b", "]", ["[", "#"], "x", "y"]})
ok("multiline_basic", 'text = """\nfirst\n  second\n"""\n', {"text": "first\n  second\n"})
ok("multiline_inline", 't = """one\ntwo""" # c\nu = """single"""\ne = """"""\nv = """\n"""\n',
   {"t": "one\ntwo", "u": "single", "e": "", "v": ""})
ok("multiline_escapes", 's = """x\\ty \\"\\"\\" z\\\n    joined\\u0021\nend"""\n', {"s": 'x\ty """ zjoined!\nend'})
ok("multiline_blank_lines", 's = """\n\na\n\n"""\nk = 1\n', {"s": "\na\n\n", "k": 1})
ok("multiline_quotes_inside", 'q = """say "hi" and ""ok"" """\n', {"q": 'say "hi" and ""ok"" '})
ok("multiline_in_list", 'l = ["a", """\nb\nc""", \'d\']\n', {"l": ["a", "b\nc", "d"]})
ok("crlf", 'x = 1\r\n[s]\r\ny = "v"\r\nz = [1,\r\n 2]\r\n', {"x": 1, "s": {"y": "v", "z": [1, 2]}})
ok("crlf_multiline", 'a = """\r\nl1\r\nl2\r\n"""\r\nb = 1\r\n', {"a": "l1\nl2\n", "b": 1})
ok("no_final_newline", 'a = 1\nb = "x"', {"a": 1, "b": "x"})
ok("bare_token_at_end", "a = 1\nflag = true", {"a": 1, "flag": True})
ok("same_key_in_other_tables", 'name = "top"\n[a]\nname = "a"\n[b]\nname = "b"\n[a.sub]\nname = "sub"\n',
   {"name": "top", "a": {"name": "a", "sub": {"name": "sub"}}, "b": {"name": "b"}})
ok("strings_that_look_like_syntax", 's1 = "#"\ns2 = "[not a section]"\ns3 = "a = b"\ns4 = \'"""\'\ne = ""\ne2 = "" # c\n',
   {"s1": "#", "s2": "[not a section]", "s3": "a = b", "s4": '"""', "e": "", "e2": ""})
ok("non_ascii_text", 'k = "caf\u00e9" # caf\u00e9\n', {"k": "caf\u00e9"})

# ---- malformed documents: exact line, column and message ----
bad("no_equals_word", "key value\n", 1, 5, "expected '='")
bad("no_equals_end_of_line", "a = 1\nkey", 2, 4, "expected '='")
bad("dotted_key", "a.b = 1\n", 1, 2, "expected '='")
bad_all("invalid_key", "invalid key", [("= 1\n", 1, 1), ("ok = 1\n  9a = 1\n", 2, 3), ('a = 1\n\n  "k" = 2\n', 3, 3),
                                       ("-x = 1\n", 1, 1), ("]\n", 1, 1)])
bad_all("missing_value", "missing value", [("key =\n", 1, 6), ("key =   \n", 1, 9), ("key = # c\n", 1, 7),
                                           ("a =\n  1\n", 1, 4), ("k=", 1, 3)])
bad_all("invalid_integers", "invalid value", [("a = 007\n", 1, 5), ("a = 1__0\n", 1, 5), ("a = 1_\n", 1, 5), ("a = _1\n", 1, 5),
                                              ("a = 0_1\n", 1, 5), ("a = 0X1F\n", 1, 5), ("a = 0x\n", 1, 5), ("a = +\n", 1, 5),
                                              ("a = 0x_1\n", 1, 5), ("a = --1\n", 1, 5), ("a = 12abc\n", 1, 5)])
bad_all("invalid_floats", "invalid value", [("a = .5\n", 1, 5), ("a = 1.\n", 1, 5), ("a = 1.5.2\n", 1, 5), ("a = 1e\n", 1, 5),
                                            ("a = 01.5\n", 1, 5), ("a = 1_0.5\n", 1, 5), ("a = 1.5e\n", 1, 5),
                                            ("a = inf\n", 1, 5), ("a = 1.0_1\n", 1, 5)])
bad_all("invalid_words", "invalid value", [("a = True\n", 1, 5), ("a = NULL\n", 1, 5), ("a = yes\n", 1, 5),
                                           ("x = 1\n  a   =   nil\n", 2, 11), ("key == 1\n", 1, 6), ("x = ]\n", 1, 5)])
bad("junk_after_number", "a = 1 2\n", 1, 7, "unexpected character")
bad("junk_after_string", 'a = "x" "y"\n', 1, 9, "unexpected character")
bad("comma_ends_token", "a = 12,5\n", 1, 7, "unexpected character")
bad_all("junk_after_header", "unexpected character", [("[a]]\n", 1, 4), ("[a] x = 1\n", 1, 5), ("k = 1\n [a.b]  [c]\n", 2, 9)])
bad("unterminated_basic", 'a = 1\nb = "abc\nc = "x"\n', 2, 5, "unterminated string")
bad("unterminated_literal", "a = 'abc\n'\n", 1, 5, "unterminated string")
bad("invalid_escape", 'a = "ab\\qc"\n', 1, 8, "invalid escape")
bad_all("invalid_unicode_escape", "invalid escape", [('a = "x\\u12G4"\n', 1, 7), ('a = "x\\u12"\n', 1, 7), ('a = "\\x41"\n', 1, 6)])
bad("backslash_at_line_end", 'a = "abc\\\n', 1, 9, "invalid escape")
bad("escape_before_unterminated", 'a = "ab\\q\n', 1, 8, "invalid escape")
bad("multiline_unterminated", 'x = 1\ns = """abc\ndef\n', 2, 5, "unterminated string")
bad("multiline_unterminated_last_line", 'x = 1\n\n  s = """', 3, 7, "unterminated string")
bad("multiline_invalid_escape", 's = """\nok\n  bad \\z here\n"""\n', 3, 7, "invalid escape")
bad("multiline_junk_after_close", 's = """a\nb""" x\n', 2, 6, "unexpected character")
bad("list_missing_comma", "l = [1 2]\n", 1, 8, "expected ',' or ']'")
bad("list_missing_comma_lines", 'l = [\n  "a"\n  "b"\n]\n', 3, 3, "expected ',' or ']'")
bad("list_unterminated", "l = [1, 2\n", 1, 5, "unterminated list")
bad("list_unterminated_inner", "x = 1\nl = [\n 1,\n [2,\n", 4, 2, "unterminated list")
bad_all("list_empty_slot", "invalid value", [("l = [1,, 2]\n", 1, 8), ("l = [,]\n", 1, 6), ("l = [\n  1,\n  ,\n]\n", 3, 3)])
bad("list_junk_after", "l = [1, 2] 3\n", 1, 12, "unexpected character")
bad("list_swallows_next_entry", "l = [1,\nb = 2\n", 2, 1, "invalid value")
bad("list_unterminated_string", 'l = ["a,\n"b"]\n', 1, 6, "unterminated string")
bad("duplicate_key", "a = 1\nb = 2\n  a = 3\n", 3, 3, "duplicate key")
bad("duplicate_key_in_section", "[s]\nk = 1\n[t]\nk = 2\nk = 3\n", 5, 1, "duplicate key")
bad("duplicate_key_multiline_value", "k = 1\n k = [\n  1\n]\n", 2, 2, "duplicate key")
bad("key_is_already_a_table", "[a.b]\n[a]\nb = 1\n", 3, 1, "duplicate key")
bad("duplicate_section", "[a]\nx = 1\n[b]\n  [a]\n", 4, 3, "duplicate section")
bad("duplicate_section_after_implicit", "[a.b]\n[a]\n[c]\n[a]\n", 4, 1, "duplicate section")
bad_all("section_over_value", "duplicate section", [("a = 1\n[a]\n", 2, 1), ("[s]\nx = 1\n[s.x.y]\n", 3, 1), ("[s]\nx = 1\n[s.x]\n", 3, 1)])
bad_all("invalid_section_name", "invalid section name", [("[]\n", 1, 2), ("[a.]\n", 1, 4), ("[.a]\n", 1, 2), ("[a b]\n", 1, 3),
                                                        ("[a\n", 1, 3), ("[a..b]\n", 1, 4), ("[ a]\n", 1, 2), ("[1a]\n", 1, 2),
                                                        ("x = 1\n  [a.b # c\n", 2, 7), ("[a.b", 1, 5)])
bad_all("syntax_before_duplicates", "unexpected character", [("a = 1\na = 2 junk\n", 2, 7), ("[s]\n[s] x\n", 2, 5)])
bad("crlf_columns", "a = 1\r\nb =\r\n", 2, 4, "missing value")
bad("non_ascii_columns", 'k = "\u00e9\u00e9" x\n', 1, 10, "unexpected character")
bad("tab_is_one_column", 'a\t=\t"x"\tz\n', 1, 9, "unexpected character")
bad("first_problem_wins", "ok = 1\nbad = 01\nworse\n", 2, 7, "invalid value")


def api():
    r = py_json("import json, kcf\ne = kcf.ParseError(3, 4, 'x')\n"
                "print(json.dumps([isinstance(e, Exception), e.line, e.col, e.message, str(e), "
                "issubclass(kcf.ParseError, Exception), type(kcf.parse('a = 1')).__name__]))")
    assert r == [True, 3, 4, "x", "3:4: x", True, "dict"], r


case("parse_error_api", api)
finish()
''',
    },
    # ==================== house_rules ====================
    {
        "id": 'house_rules',
        "prompt": ('This is the durations library (package durations/, tests in tests/). TICKET.md describes two '
                   'tickets to deliver together as one change set: #482, a new public function humanize(seconds, '
                   'max_units=2), and #479, a bug in parse() with negative durations. Implement both exactly as the '
                   'tickets specify. The project has house rules in CONTRIBUTING.md; follow every one of them, '
                   'because the change set is graded on the feature, on the bug fix, and on each rule of '
                   'CONTRIBUTING.md separately. Do not change CONTRIBUTING.md, LICENSE or TICKET.md. Finish by '
                   'running python3 -m unittest discover -s tests.'),
        "files": {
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
            'CONTRIBUTING.md': r'''# Contributing to durations

Thanks for helping. The package is small on purpose, and it stays maintainable because every
change set follows the same rules. A change set that breaks one of them is sent back, however
good the code is, so please read this file to the end before you start. "Change set" means
everything you deliver together: usually one feature or one fix, sometimes several tickets.

## 1. Where code goes

- `durations/parser.py` turns text into seconds, `durations/formatter.py` turns seconds into
  text, `durations/arith.py` holds operations on duration texts, `durations/units.py` is the
  unit table and `durations/errors.py` the exception. A new function goes into the module
  whose job it matches.
- Do not add modules to the package and do not rename the existing ones.
- Reuse the unit table in `durations/units.py`; never write unit sizes or unit names a second
  time.

## 2. The public API

- A name is public when it is listed in `__all__` in `durations/__init__.py`. Every public
  function is imported there and listed there.
- `__all__` is a literal list and is kept sorted the way Python's `sorted()` sorts it (plain
  character order, so `DurationError` comes before the lower-case names). Insert a new name
  at its place; do not append it.

## 3. Code rules

- Standard library only. `dependencies` in `pyproject.toml` stays an empty list, and no file
  of the project imports a third-party package. That includes the tests: `unittest`, no pytest.
- Every public function has a type hint on each parameter and on the return value.
- Every public function has a docstring. Its first line is one sentence that ends with a
  period.
- Bad input is reported with `DurationError`. The package never raises `ValueError` or
  `TypeError` itself (`raise ValueError(...)` does not appear in it).
- No `print` calls in the package.
- No line of a Python file is longer than 100 characters.

## 4. Tests

- Tests live in `tests/`, in files named `test_*.py`, and use `unittest`.
- Every ticket of a change set comes with at least one new test.
- A test method is named `test_<function>_<what it checks>`, where `<function>` is the public
  function under test, for example `test_parse_rejects_repeated_unit`.
- The whole suite passes: `python3 -m unittest discover -s tests`.

## 5. Documentation

- `API.md` has one entry per public name, in the order of `__all__`. An entry is a heading
  `## name`, an empty line, the signature in backticks exactly as it is written in the code
  (without `def` and without the final colon), an empty line, and a description of at least
  one sentence.
- The table "Public names" in `README.md` has one row per public name, in the order of
  `__all__`: the name in backticks and a one-line summary.

## 6. Version

- The version is written in two places that must always be equal: `__version__` in
  `durations/__init__.py` and `version` in `pyproject.toml`.
- The version is `MAJOR.MINOR.PATCH`. Every change set changes it exactly once:
  - a change set that only fixes bugs increases `PATCH` by one;
  - a change set that adds a public function increases `MINOR` by one and sets `PATCH` to 0,
    whatever else it contains;
  - `MAJOR` is decided by the maintainers. Never change it.

## 7. Changelog

- Every change set adds one section at the top of `CHANGELOG.md`, above the previous release.
  Sections of earlier releases are never edited.
- The section heading is `## [X.Y.Z] - YYYY-MM-DD` with the new version and the date of the
  change.
- Inside the section the entries are grouped under the headings `### Added` (new public
  functions), `### Changed` (changed behaviour that is not a bug fix) and `### Fixed` (bug
  fixes), in this order. A heading without entries is left out.
- One entry per ticket. An entry is a single line that starts with `- `, names the public
  function it is about in backticks, and ends with the ticket number in parentheses and a
  period, for example:

      - `parse` rejects a unit that appears twice, as in `1h2h` (#463).

## 8. Files you do not touch

`CONTRIBUTING.md`, `LICENSE` and `TICKET.md` are maintained by the maintainers only.

## Checklist

Before you hand in a change set, go through sections 1 to 8 once more. Most rejected change
sets were correct code with a forgotten housekeeping step.
''',
            'LICENSE': r'''MIT License

Copyright (c) 2026 The durations maintainers

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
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
| `parse` | A duration text to seconds. |
| `scale` | A duration text multiplied by a whole factor. |

Details are in [API.md](API.md), the history in [CHANGELOG.md](CHANGELOG.md), and the rules
for changes in [CONTRIBUTING.md](CONTRIBUTING.md).
''',
            'TICKET.md': r'''# Work for this change set

Two tickets, to be delivered together as one change set (one release).

## #482 Feature: humanize()

Add a public function

    humanize(seconds: int, max_units: int = 2) -> str

that writes a number of seconds for people: `humanize(5400)` is `1 hour, 30 minutes`.

1. The units are week, day, hour, minute and second, with the sizes used everywhere else in
   the package.
2. Zero is `0 seconds`. A negative value is the text of its absolute value with `minus ` in
   front: `humanize(-90)` is `minus 1 minute, 30 seconds`.
3. The leading unit is the largest unit that fits at least once in the absolute value. At
   most `max_units` units are shown: the leading unit and the units that follow it in the list
   of rule 1. The last of those is the smallest shown unit; there is nothing below the second,
   so fewer than `max_units` units may be available.
4. The absolute value is rounded to a whole number of the smallest shown unit, halves up, and
   the rounded value is then split into units from the week down. Rounding can therefore carry
   into a larger unit: 59 minutes 30 seconds with `max_units=1` is `1 hour`, not `60 minutes`.
5. Units with a zero count are left out. The others are written as count, space and name, with
   an `s` added to the name unless the count is 1, and are joined with a comma and a space.
6. `seconds` must be an integer, as for `format_duration` (same error). `max_units` must be an
   integer of at least 1; otherwise the error message is `max_units must be at least 1`.

| call | result |
|------|--------|
| `humanize(5400)` | `1 hour, 30 minutes` |
| `humanize(3600)` | `1 hour` |
| `humanize(3661)` | `1 hour, 1 minute` |
| `humanize(3661, 3)` | `1 hour, 1 minute, 1 second` |
| `humanize(3570, 1)` | `1 hour` |
| `humanize(90, 1)` | `2 minutes` |
| `humanize(86700)` | `1 day` |
| `humanize(0)` | `0 seconds` |
| `humanize(-90)` | `minus 1 minute, 30 seconds` |

## #479 Bug: parse() gets negative durations wrong

`parse("-1h30m")` returns -1800. A leading `-` is the sign of the whole duration, so the
answer is -5400. Durations with a single component are not affected. Everything that is built
on `parse` (`add`, `scale`) inherits the mistake.
''',
            'durations/__init__.py': r'''"""durations: compact duration texts such as ``1h30m``, to seconds and back."""
from .arith import add, scale
from .errors import DurationError
from .formatter import format_duration
from .parser import parse

__version__ = "1.4.2"

__all__ = ["DurationError", "add", "format_duration", "parse", "scale"]
''',
            'durations/arith.py': r'''"""Operations on duration texts."""
from .errors import DurationError
from .formatter import format_duration
from .parser import parse


def add(first: str, second: str) -> str:
    """Return the sum of two duration texts as a duration text."""
    return format_duration(parse(first) + parse(second))


def scale(text: str, factor: int) -> str:
    """Return a duration text multiplied by a whole factor."""
    if isinstance(factor, bool) or not isinstance(factor, int):
        raise DurationError("factor must be an integer")
    return format_duration(parse(text) * factor)
''',
            'durations/errors.py': r'''"""The one exception type of the package."""


class DurationError(ValueError):
    """Raised for text that is not a duration and for arguments that are out of range."""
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
        value = count * SECONDS[symbol]
        if negative and rank == -1:
            value = -value
        seconds += value
        rank = RANK[symbol]
        position = match.end()
    return seconds
''',
            'durations/units.py': r'''"""The unit table shared by the parser and the formatter."""

# (symbol, English name, seconds), largest first
UNITS = (
    ("w", "week", 7 * 24 * 3600),
    ("d", "day", 24 * 3600),
    ("h", "hour", 3600),
    ("m", "minute", 60),
    ("s", "second", 1),
)

SECONDS = {symbol: size for symbol, _name, size in UNITS}
RANK = {symbol: rank for rank, (symbol, _name, _size) in enumerate(UNITS)}
''',
            'pyproject.toml': r'''[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "durations"
version = "1.4.2"
description = "Compact duration texts such as 1h30m, to seconds and back."
readme = "README.md"
requires-python = ">=3.10"
license = { file = "LICENSE" }
dependencies = []

[tool.setuptools]
packages = ["durations"]
''',
            'tests/test_durations.py': r'''import unittest

from durations import DurationError, add, format_duration, parse, scale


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
        "unchanged": ['CONTRIBUTING.md', 'LICENSE', 'TICKET.md'],
        "check": r'''import ast
import datetime
import re
import tomllib
from pathlib import Path

#EMBED OLD_CHANGELOG CHANGELOG.md
#EMBED OLD_TESTS tests/test_durations.py
#EMBED OLD_CONTRIBUTING CONTRIBUTING.md
#EMBED OLD_LICENSE LICENSE
#EMBED OLD_TICKET TICKET.md

PUBLIC = ["DurationError", "add", "format_duration", "humanize", "parse", "scale"]
MODULES = ["__init__.py", "arith.py", "errors.py", "formatter.py", "parser.py", "units.py"]

PRELUDE = r"""
import json, sys
sys.path.insert(0, ".")
import durations


def call(name, *args):
    try:
        return getattr(durations, name)(*args)
    except Exception as e:
        return ["raised", type(e).__name__, str(e), isinstance(e, durations.DurationError)]

"""


def results(calls):
    """calls: [(function name, args...)] -> the values, run in one subprocess"""
    return py_json(PRELUDE + f"out = [call(*c) for c in {calls!r}]\nprint(json.dumps(out))\n", timeout=15)


def expect(table):
    """table: [((name, args...), expected value)]"""
    got = results([c for c, _ in table])
    for (c, want), g in zip(table, got):
        assert g == want, f"{c[0]}({', '.join(map(repr, c[1:]))}): got {g!r}, expected {want!r}"


def read(name):
    path = Path(name)
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def tree_of(name):
    text = read(name)
    assert text, f"{name} is missing"
    return ast.parse(text)


def py_files():
    return sorted(p for d in ("durations", "tests") for p in Path(d).rglob("*.py"))


def dunder_all():
    for node in tree_of("durations/__init__.py").body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            assert isinstance(node.value, ast.List), "__all__ is not a literal list"
            return [ast.literal_eval(e) for e in node.value.elts]
    raise AssertionError("no __all__ in durations/__init__.py")


def public_functions():
    """name -> FunctionDef of every top-level function of the package that is in __all__"""
    names = set(dunder_all())
    found = {}
    for path in sorted(Path("durations").glob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                found[node.name] = (path.name, node)
    return found


# ---- the feature (#482) ----

def c_feature_ticket_examples():
    expect([(("humanize", 5400), "1 hour, 30 minutes"), (("humanize", 3600), "1 hour"),
            (("humanize", 3661), "1 hour, 1 minute"), (("humanize", 3661, 3), "1 hour, 1 minute, 1 second"),
            (("humanize", 3570, 1), "1 hour"), (("humanize", 90, 1), "2 minutes"), (("humanize", 86700), "1 day"),
            (("humanize", 0), "0 seconds"), (("humanize", -90), "minus 1 minute, 30 seconds")])


def c_feature_rounding_and_carry():
    expect([(("humanize", 89, 1), "1 minute"), (("humanize", 9000, 1), "3 hours"),
            (("humanize", 129600, 1), "2 days"), (("humanize", 126000, 1), "1 day"),
            (("humanize", 7199), "2 hours"), (("humanize", 86399, 2), "1 day"),
            (("humanize", 604799, 1), "1 week"), (("humanize", 604799, 2), "1 week"),
            (("humanize", 1000000000, 2), "1653 weeks, 3 days"), (("humanize", 30, 1), "30 seconds")])


def c_feature_max_units():
    expect([(("humanize", 788645, 5), "1 week, 2 days, 3 hours, 4 minutes, 5 seconds"),
            (("humanize", 788645), "1 week, 2 days"), (("humanize", 788645, 3), "1 week, 2 days, 3 hours"),
            (("humanize", 604799, 4), "6 days, 23 hours, 59 minutes, 59 seconds"),
            (("humanize", 86399, 3), "23 hours, 59 minutes, 59 seconds"),
            (("humanize", 3661, 9), "1 hour, 1 minute, 1 second"), (("humanize", 45, 3), "45 seconds"),
            (("humanize", 3599, 2), "59 minutes, 59 seconds")])


def c_feature_zero_negative_plural():
    expect([(("humanize", 1), "1 second"), (("humanize", -1), "minus 1 second"), (("humanize", 59), "59 seconds"),
            (("humanize", 61), "1 minute, 1 second"), (("humanize", 120), "2 minutes"),
            (("humanize", 691200), "1 week, 1 day"), (("humanize", 1209600), "2 weeks"),
            (("humanize", -3570, 1), "minus 1 hour"), (("humanize", -788645, 3), "minus 1 week, 2 days, 3 hours"),
            (("humanize", 0, 5), "0 seconds")])


def c_feature_errors():
    bad_units = ["raised", "DurationError", "max_units must be at least 1", True]
    bad_seconds = ["raised", "DurationError", "seconds must be an integer", True]
    expect([(("humanize", 10, 0), bad_units), (("humanize", 10, -2), bad_units), (("humanize", 0, 0), bad_units),
            (("humanize", 1.5), bad_seconds), (("humanize", "90"), bad_seconds),
            (("format_duration", 1.5), bad_seconds)])


# ---- the bug (#479) ----

def c_bug_parse_sign():
    expect([(("parse", "-1h30m"), -5400), (("parse", "-1w2d3h4m5s"), -788645), (("parse", "+1h30m"), 5400),
            (("parse", " -2d12h "), -216000), (("parse", "-45s"), -45), (("parse", "1h30m"), 5400)])


def c_bug_dependents_and_regressions():
    not_a_duration = ["raised", "DurationError"]
    got = results([("add", "-1h30m", "2h"), ("scale", "-1h30m", 2), ("scale", "-1m30s", -2), ("add", "-1d1s", "1d"),
                   ("add", "45m", "30m"), ("parse", "1d2h3m4s"), ("parse", "30m1h"), ("parse", "-"), ("parse", "1h-30m"),
                   ("parse", "--1h")])
    want = ["30m", "-3h", "3m", "-1s", "1h15m", 93784]
    assert got[:6] == want, f"got {got[:6]!r}, expected {want!r}"
    for g in got[6:]:
        assert isinstance(g, list) and g[:2] == not_a_duration, f"invalid text must still raise DurationError, got {g!r}"


# ---- housekeeping (CONTRIBUTING.md) ----

def api_entries():
    text = read("API.md")
    assert text, "API.md is missing"
    return [(m[1], text[m.end():].split("\n## ", 1)[0]) for m in re.finditer(r"(?m)^## (\S+)[ \t]*$", text)]


def c_api_entry_format():
    entries = dict(api_entries())
    assert "humanize" in entries, "API.md has no '## humanize' entry"
    lines = entries["humanize"].split("\n")[1:]    # what follows the heading line
    assert len(lines) > 3 and lines[0] == "" and lines[1] != "", "heading, one empty line, signature"
    assert lines[1] == "`humanize(seconds: int, max_units: int = 2) -> str`", f"signature line is {lines[1]!r}"
    assert lines[2] == "", "an empty line follows the signature"
    body = " ".join(line.strip() for line in lines[3:]).strip()
    assert len(body) >= 20 and "." in body, "the entry needs a description of at least one sentence"


def c_api_order_matches_all():
    names = [n for n, _ in api_entries()]
    assert names == dunder_all(), f"API.md entries {names} are not __all__ {dunder_all()}"


def c_all_sorted_and_exported():
    names = dunder_all()
    assert names == PUBLIC, f"__all__ is {names}, expected {PUBLIC}"
    out = py_json(PRELUDE + "print(json.dumps([sorted(n for n in durations.__all__ if not hasattr(durations, n)),"
                            " callable(getattr(durations, 'humanize', None))]))", timeout=15)
    assert out == [[], True], "a name of __all__ is not importable from durations"


def c_placement_no_new_modules():
    found = public_functions()
    assert "humanize" in found, "no top-level function humanize in the package"
    assert found["humanize"][0] == "formatter.py", f"humanize is defined in {found['humanize'][0]}"
    assert found["parse"][0] == "parser.py" and found["format_duration"][0] == "formatter.py"
    modules = sorted(p.name for p in Path("durations").glob("*.py"))
    assert modules == MODULES, f"modules of the package: {modules}"
    names = {u + s for u in ("week", "day", "hour", "minute", "second") for s in ("", "s")}
    for path in sorted(Path("durations").glob("*.py")):
        if path.name == "units.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
                repeated = node.value in (604800, 86400, 3600) or (isinstance(node.value, str) and node.value in names)
                assert not repeated, f"{path}:{node.lineno} repeats the unit table ({node.value!r})"


def c_version_bumped_in_both_places():
    version = None
    for node in tree_of("durations/__init__.py").body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets):
            version = ast.literal_eval(node.value)
    assert version == "1.5.0", f"__version__ is {version!r}, expected '1.5.0'"
    project = tomllib.loads(read("pyproject.toml")).get("project", {})
    assert project.get("version") == "1.5.0", f"pyproject version is {project.get('version')!r}, expected '1.5.0'"


def new_section():
    """(heading line, {subsection: [lines]}, order of subsections) of the first release section"""
    text = read("CHANGELOG.md")
    assert text.startswith("# Changelog\n"), "CHANGELOG.md does not start with '# Changelog'"
    heads = list(re.finditer(r"(?m)^## .*$", text))
    assert heads, "no release section"
    body = text[heads[0].end():heads[1].start() if len(heads) > 1 else len(text)]
    subs, order, current = {}, [], None
    for line in body.split("\n"):
        if line.startswith("### "):
            current = line
            order.append(line)
            subs[line] = []
        elif line.strip():
            assert current, f"text outside a subsection: {line!r}"
            subs[current].append(line)
    return heads[0][0], subs, order


ENTRY = re.compile(r"- .*`\w+`.* \(#\d+\)\.")


def c_changelog_section():
    head, subs, order = new_section()
    m = re.fullmatch(r"## \[1\.5\.0\] - (\d{4}-\d{2}-\d{2})", head)
    assert m, f"top section heading is {head!r}, expected '## [1.5.0] - YYYY-MM-DD'"
    datetime.date.fromisoformat(m[1])
    text = read("CHANGELOG.md")
    start = OLD_CHANGELOG.index("## [1.4.2]")
    assert text.rstrip().endswith(OLD_CHANGELOG[start:].rstrip()), "the sections of earlier releases were edited"
    assert text.count("## [1.5.0]") == 1
    allowed = ["### Added", "### Changed", "### Fixed"]
    assert all(h in allowed for h in order), f"subsections {order}"
    assert order == [h for h in allowed if h in order], f"subsections out of order: {order}"
    assert all(subs[h] for h in order), "a subsection without entries"


def c_changelog_added_entry():
    head, subs, order = new_section()
    assert head.startswith("## [1.5.0]"), "no section for 1.5.0"
    lines = subs.get("### Added", [])
    assert lines, "no '### Added' entries in the new section"
    for line in lines:
        assert ENTRY.fullmatch(line), f"entry not in the required form: {line!r}"
    assert any("`humanize`" in line and line.endswith(" (#482).") for line in lines), \
        "no Added entry that names `humanize` and ends with (#482)."
    assert len(lines) == 1, "one entry per ticket"


def c_changelog_fixed_entry():
    head, subs, order = new_section()
    assert head.startswith("## [1.5.0]"), "no section for 1.5.0"
    lines = subs.get("### Fixed", [])
    assert lines, "no '### Fixed' entries in the new section"
    for line in lines:
        assert ENTRY.fullmatch(line), f"entry not in the required form: {line!r}"
    assert any("`parse`" in line and line.endswith(" (#479).") for line in lines), \
        "no Fixed entry that names `parse` and ends with (#479)."
    assert len(lines) == 1, "one entry per ticket"


def c_readme_table():
    rows = re.findall(r"(?m)^\| `(\w+)` \| (.+?) \|[ \t]*$", read("README.md"))
    names = [n for n, _ in rows]
    assert "humanize" in names, "README.md has no row for humanize in the table 'Public names'"
    assert names == dunder_all(), f"README rows {names} are not in the order of __all__"
    assert all(len(summary.strip()) >= 8 for _, summary in rows), "a row without a summary"


def c_no_dependencies():
    data = tomllib.loads(read("pyproject.toml"))
    project = data.get("project", {})
    assert project.get("dependencies") == [], f"dependencies = {project.get('dependencies')!r}"
    assert "optional-dependencies" not in project, "optional dependencies were added"
    assert data.get("build-system", {}).get("requires") == ["setuptools>=68"], "build requirements changed"
    for extra in Path(".").glob("requirements*.txt"):
        assert not extra.read_text().strip(), f"{extra} lists dependencies"
    files = py_files()
    assert files, "no Python files"
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods = [node.module or ""]
            for mod in mods:
                top = mod.split(".")[0]
                assert top in sys.stdlib_module_names or top == "durations", f"{path} imports {mod}"


def c_hints_and_docstrings():
    found = public_functions()
    assert {"add", "format_duration", "parse", "scale"} <= set(found), f"public functions found: {sorted(found)}"
    for name, (_module, fn) in found.items():
        a = fn.args
        params = a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]
        missing = [p.arg for p in params if p.annotation is None]
        assert not missing, f"{name}: no type hint on {missing}"
        assert fn.returns is not None, f"{name}: no return type hint"
        doc = ast.get_docstring(fn)
        assert doc, f"{name}: no docstring"
        assert doc.split("\n")[0].rstrip().endswith("."), f"{name}: the first docstring line does not end with a period"


def c_no_bare_errors_no_print():
    for path in sorted(Path("durations").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Raise) and node.exc is not None:
                exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                name = exc.id if isinstance(exc, ast.Name) else getattr(exc, "attr", "")
                assert name not in ("ValueError", "TypeError"), f"{path}:{node.lineno} raises {name}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "print", f"{path}:{node.lineno} calls print"
    assert len(list(Path("durations").glob("*.py"))) >= 5, "the package lost modules"


def c_line_length():
    files = py_files()
    assert len(files) >= 7, "Python files are missing"
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
            assert len(line) <= 100, f"{path}:{number} has {len(line)} characters"


def test_names(text):
    return {n.name for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name.startswith("test")}


def c_tests_added_and_pass():
    old = test_names(OLD_TESTS)
    now = set()
    for path in sorted(Path("tests").rglob("test_*.py")):
        now |= test_names(path.read_text(encoding="utf-8"))
    new = now - old
    assert any(n.startswith("test_humanize_") for n in new), "no new test named test_humanize_..."
    assert any(n.startswith(("test_parse_", "test_add_", "test_scale_")) for n in new), \
        "no new test for ticket #479 (test_parse_...)"
    for n in sorted(new):
        assert re.fullmatch(r"test_(add|format_duration|humanize|parse|scale)_\w+", n), \
            f"test name {n} is not test_<function>_<what it checks>"
    assert old <= now, f"tests were removed: {sorted(old - now)}"
    rc, out, err = sh([sys.executable, "-m", "unittest", "discover", "-s", "tests"], timeout=40)
    assert rc == 0, "the test suite fails: " + (err.strip().splitlines() or ["?"])[-1]
    m = re.search(r"Ran (\d+) tests?", err)
    assert m and int(m[1]) >= len(old) + 2, "the new tests did not run"


def c_protected_files():
    assert read("CONTRIBUTING.md") == OLD_CONTRIBUTING, "CONTRIBUTING.md was changed"
    assert read("LICENSE") == OLD_LICENSE, "LICENSE was changed"
    assert read("TICKET.md") == OLD_TICKET, "TICKET.md was changed"
    assert read("durations/__init__.py") and read("pyproject.toml"), "project files are missing"


case("feature_ticket_examples", c_feature_ticket_examples)
case("feature_rounding_and_carry", c_feature_rounding_and_carry)
case("feature_max_units", c_feature_max_units)
case("feature_zero_negative_plural", c_feature_zero_negative_plural)
case("feature_errors", c_feature_errors)
case("bug_parse_sign", c_bug_parse_sign)
case("bug_dependents_and_regressions", c_bug_dependents_and_regressions)
case("api_entry_format", c_api_entry_format)
case("api_order_matches_all", c_api_order_matches_all)
case("all_sorted_and_exported", c_all_sorted_and_exported)
case("placement_no_new_modules", c_placement_no_new_modules)
case("version_bumped_in_both_places", c_version_bumped_in_both_places)
case("changelog_section", c_changelog_section)
case("changelog_added_entry", c_changelog_added_entry)
case("changelog_fixed_entry", c_changelog_fixed_entry)
case("readme_table", c_readme_table)
case("no_dependencies", c_no_dependencies)
case("hints_and_docstrings", c_hints_and_docstrings)
case("no_bare_errors_no_print", c_no_bare_errors_no_print)
case("line_length", c_line_length)
case("tests_added_and_pass", c_tests_added_and_pass)
case("protected_files", c_protected_files)
finish()
''',
    },
]

for _task in XHARD_TASKS:
    _task["check"] = _HARNESS + re.sub(r"(?m)^#EMBED (\w+) (\S+)$",
                                       lambda m: f"{m[1]} = {_task['files'][m[2]]!r}", _task["check"])


def write_files(work: Path, files: dict) -> None:
    for name, text in files.items():
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text(text)


def run_check(task: dict, files: dict):
    """Run the task's check on `files` in a fresh directory -> (returncode, (passed, total) or None, seconds, stderr)."""
    with tempfile.TemporaryDirectory(prefix="xhard-") as d:
        work = Path(d)
        write_files(work, files)
        (work / "check_task.py").write_text(task["check"])
        t0 = time.monotonic()
        try:
            r = subprocess.run([sys.executable, "check_task.py"], cwd=work, capture_output=True, text=True, timeout=120,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            rc, out, err = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired:
            rc, out, err = -1, "", "the check did not finish in 120 s"
        wall = time.monotonic() - t0
    m = re.fullmatch(r"SCORE (\d+)/(\d+)", (out.strip().splitlines() or [""])[-1])
    return rc, (int(m[1]), int(m[2])) if m else None, wall, err.strip()


def selftest(only: list | None = None) -> int:
    from agent_tasks_xhard_solutions import SOLUTIONS

    problems = []
    ids = [t["id"] for t in XHARD_TASKS]
    if len(set(ids)) != len(ids):
        problems.append("task ids are not unique")
    for extra in sorted(set(SOLUTIONS) - set(ids)):
        problems.append(f"{extra}: a solution without a task")
    for task in XHARD_TASKS:
        tid = task["id"]
        if only and tid not in only:
            continue
        bad = []
        solution = SOLUTIONS.get(tid)
        if solution is None:
            problems.append(f"{tid}: no reference solution")
            continue
        for name in task.get("unchanged", []):
            if name not in task["files"]:
                bad.append(f"unchanged file {name} is not a fixture file")
            elif solution.get(name, task["files"][name]) != task["files"][name]:
                bad.append(f"the solution changes {name}")
        for name, text in {**task["files"], **solution, "prompt": task["prompt"], "check": task["check"]}.items():
            if not text.isascii():
                bad.append(f"{name} is not ASCII")
        rc, score, wall, err = run_check(task, task["files"])
        line = f"{tid:15s} pristine {'%d/%d' % score if score else '?':>7s} {wall:5.1f} s"
        if rc == 0 or not score or score[0] >= score[1]:
            bad.append(f"the pristine fixture must fail with SCORE a/b, a < b (exit {rc}, score {score}): {err[-200:]}")
        total = score[1] if score else None
        rc, score, wall, err = run_check(task, {**task["files"], **solution})
        line += f"   solution {'%d/%d' % score if score else '?':>7s} {wall:5.1f} s"
        if rc != 0 or not score or score[0] != score[1] or score[1] != total:
            bad.append(f"the solution must pass with SCORE {total}/{total} (exit {rc}, score {score}): {err[-300:]}")
        print(("ok    " if not bad else "FAIL  ") + line, flush=True)
        problems += [f"{tid}: {b}" for b in bad]
    if problems:
        print(f"SELFTEST FAILED ({len(problems)} problems)")
        for p in problems:
            print("  -", p)
        return 1
    print("SELFTEST OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="check every task against its pristine fixture and its solution")
    ap.add_argument("--tasks", help="comma-separated task ids for --selftest (default: all)")
    ap.add_argument("--extract", nargs=2, metavar=("ID", "DIR"), help="write the fixture and check_task.py of a task to DIR")
    ap.add_argument("--solved", action="store_true", help="with --extract: put the reference solution on top")
    args = ap.parse_args()
    if args.extract:
        task = next((t for t in XHARD_TASKS if t["id"] == args.extract[0]), None)
        if task is None:
            ap.error(f"unknown task {args.extract[0]!r}")
        files = dict(task["files"])
        if args.solved:
            from agent_tasks_xhard_solutions import SOLUTIONS
            files.update(SOLUTIONS[task["id"]])
        write_files(Path(args.extract[1]), {**files, "check_task.py": task["check"]})
        print(task["prompt"])
        return 0
    if args.selftest:
        return selftest(args.tasks.split(",") if args.tasks else None)
    for t in XHARD_TASKS:
        print(f"{t['id']:15s} {len(t['files']):2d} files  {t['prompt'][:90]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
