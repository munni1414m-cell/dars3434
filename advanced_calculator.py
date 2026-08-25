"""
Advanced Calculator (advanced_calculator.py)

Features:
- Safe expression evaluation using Python AST (prevents arbitrary code execution).
- Supports arithmetic, parentheses, variables, assignments (e.g. x = 3.5), and history.
- Math functions: sin, cos, tan, asin, acos, atan, sinh, cosh, tanh,
  log (natural), log10, sqrt, exp, pow, factorial, degrees, radians
- Constants: pi, e, tau
- Support for complex numbers using j suffix (e.g. 1+2j)
- Commands (start with colon):
    :help    show help
    :vars    list defined variables
    :history show input history
    :clear   clear variables (keeps ans)
    :quit    exit
    :mode deg|rad switch degrees/radians for trig functions
- Keeps last answer in variable 'ans'

Usage: python advanced_calculator.py

This file is intended as a single-file advanced calculator CLI.
"""

from __future__ import annotations
import ast
import math
import cmath
import operator
import readline
import sys
from typing import Any, Dict, Tuple, List

# Allowed math functions mapped to callables.
MATH_FUNCS = {
    'sin': math.sin,
    'cos': math.cos,
    'tan': math.tan,
    'asin': math.asin,
    'acos': math.acos,
    'atan': math.atan,
    'sinh': math.sinh,
    'cosh': math.cosh,
    'tanh': math.tanh,
    'log': math.log,      # natural log: log(x) or log(x, base)
    'log10': math.log10,
    'sqrt': math.sqrt,
    'exp': math.exp,
    'pow': pow,
    'factorial': math.factorial,
    'degrees': math.degrees,
    'radians': math.radians,
}

CONSTANTS = {
    'pi': math.pi,
    'e': math.e,
    'tau': math.tau if hasattr(math, 'tau') else math.pi * 2,
    'j': 1j,
}

# Safe operators mapping
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

class SafeEvaluator(ast.NodeVisitor):
    """Evaluate a restricted subset of Python expressions safely.

    Supports: numbers (int/float/complex), binary ops, unary ops, function calls
    to allowed functions, variable names from a provided environment, and
    assignments at top-level handled by the caller.
    """
    def __init__(self, env: Dict[str, Any], trig_mode: str = 'rad'):
        self.env = env
        self.trig_mode = trig_mode  # 'rad' or 'deg'

    def visit(self, node):
        method = 'visit_' + node.__class__.__name__
        return getattr(self, method, self.generic_visit)(node)

    def visit_Module(self, node: ast.Module):
        if len(node.body) != 1:
            raise ValueError('Only single expressions are allowed')
        return self.visit(node.body[0])

    def visit_Expr(self, node: ast.Expr):
        return self.visit(node.value)

    def visit_Assign(self, node: ast.Assign):
        raise ValueError('Assignment is handled separately')

    def visit_BinOp(self, node: ast.BinOp):
        left = self.visit(node.left)
        right = self.visit(node.right)
        op_type = type(node.op)
        if op_type in _OPERATORS:
            return _OPERATORS[op_type](left, right)
        raise ValueError(f'Operator {op_type} not allowed')

    def visit_UnaryOp(self, node: ast.UnaryOp):
        operand = self.visit(node.operand)
        op_type = type(node.op)
        if op_type in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[op_type](operand)
        raise ValueError(f'Unary operator {op_type} not allowed')

    def visit_Num(self, node: ast.Num):
        return node.n

    def visit_Constant(self, node: ast.Constant):
        # Python 3.8+ uses Constant for numbers, strings, None, bool.
        if isinstance(node.value, (int, float, complex)):
            return node.value
        raise ValueError('Only numeric constants are allowed')

    def visit_Name(self, node: ast.Name):
        if node.id in self.env:
            return self.env[node.id]
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        raise NameError(f"Unknown variable or constant: {node.id}")

    def visit_Call(self, node: ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError('Only simple function calls allowed')
        fname = node.func.id
        if fname not in MATH_FUNCS:
            raise NameError(f'Function not allowed: {fname}')
        func = MATH_FUNCS[fname]
        args = [self.visit(a) for a in node.args]
        # If trig mode is degrees and function is a trig function, convert input
        if self.trig_mode == 'deg' and fname in ('sin', 'cos', 'tan', 'asin', 'acos', 'atan'):
            # For inverse trig, convert result later
            if fname in ('sin', 'cos', 'tan'):
                args = [math.radians(a) if isinstance(a, (int, float)) else a for a in args]
            # asin/acos/atan: we will convert output below
        result = func(*args)
        if self.trig_mode == 'deg' and fname in ('asin', 'acos', 'atan'):
            if isinstance(result, (int, float)):
                return math.degrees(result)
        return result

    def generic_visit(self, node):
        raise ValueError(f'Unsupported expression: {node.__class__.__name__}')


class AdvancedCalculator:
    def __init__(self):
        self.env: Dict[str, Any] = {}
        self.history: List[Tuple[str, Any]] = []
        self.trig_mode = 'rad'
        self.env.update(CONSTANTS)
        self.env['ans'] = 0

    def parse_and_eval(self, text: str) -> Any:
        text = text.strip()
        # Allow complex literals with 'j' by letting Python parse them inside the AST Constant
        try:
            node = ast.parse(text, mode='exec')
        except SyntaxError as e:
            raise ValueError('Syntax error') from e

        # Handle top-level assignment like "x = 2+3"
        if len(node.body) == 1 and isinstance(node.body[0], ast.Assign):
            assign = node.body[0]
            if len(assign.targets) != 1 or not isinstance(assign.targets[0], ast.Name):
                raise ValueError('Only simple single-target assignments allowed')
            target = assign.targets[0].id
            evaluator = SafeEvaluator(self.env, trig_mode=self.trig_mode)
            # Evaluate the value expression
            value = evaluator.visit(assign.value)
            self.env[target] = value
            self.env['ans'] = value
            self.history.append((text, value))
            return value

        # Otherwise evaluate expression
        evaluator = SafeEvaluator(self.env, trig_mode=self.trig_mode)
        result = evaluator.visit(node)
        self.env['ans'] = result
        self.history.append((text, result))
        return result

    def repl(self):
        print('Advanced Calculator — type :help for commands')
        while True:
            try:
                raw = input('> ').strip()
            except (EOFError, KeyboardInterrupt):
                print('\nExiting.')
                return

            if not raw:
                continue
            if raw.startswith(':'):
                if not self.handle_command(raw[1:].strip()):
                    return
                continue
            try:
                value = self.parse_and_eval(raw)
            except Exception as e:
                print('Error:', e)
            else:
                if isinstance(value, float):
                    # Pretty print floats with sensible precision
                    print(repr(round(value, 12)))
                else:
                    print(repr(value))

    def handle_command(self, cmd: str) -> bool:
        parts = cmd.split()
        if not parts:
            return True
        c = parts[0]
        if c == 'help':
            self.print_help()
        elif c == 'vars':
            for k, v in sorted(self.env.items()):
                print(f'{k} = {v!r}')
        elif c == 'history':
            for i, (expr, val) in enumerate(self.history[-50:], start=max(1, len(self.history)-49)):
                print(f'{i}: {expr} -> {val!r}')
        elif c == 'clear':
            keep = {'ans': self.env.get('ans', 0)}
            keep.update({k: v for k, v in CONSTANTS.items()})
            self.env = keep
            self.env['ans'] = keep.get('ans', 0)
            print('Cleared variables (constants and ans kept).')
        elif c == 'quit' or c == 'exit':
            print('Goodbye.')
            return False
        elif c == 'mode':
            if len(parts) < 2:
                print('mode', self.trig_mode)
            else:
                m = parts[1]
                if m in ('deg', 'rad'):
                    self.trig_mode = m
                    print('Trig mode set to', m)
                else:
                    print('Unknown mode:', m)
        else:
            print('Unknown command:', c)
        return True

    def print_help(self):
        print('''Commands:
:help            show this help
:vars            list variables and constants
:history         show recent expressions and results
:clear           clear user variables (constants and ans kept)
:mode deg|rad    switch degrees/radians for trig functions
:quit            exit

Usage examples:
  2 + 3 * (4 - 1)
  x = 3.5
  sin(pi/2)
  mode deg; sin(90)  # switch to degrees (use :mode deg for persistent)
  1+2j
''')


def main(argv=None):
    calc = AdvancedCalculator()
    # Prepopulate some friendly aliases
    calc.env.update({
        'ln': MATH_FUNCS['log'],
        'log10': MATH_FUNCS['log10'],
        'sqrt': MATH_FUNCS['sqrt'],
    })
    # Hook readline history file if available
    try:
        import atexit, os
        histfile = os.path.expanduser('~/.advanced_calc_history')
        try:
            readline.read_history_file(histfile)
        except FileNotFoundError:
            pass
        atexit.register(readline.write_history_file, histfile)
    except Exception:
        pass

    calc.repl()

if __name__ == '__main__':
    main()
