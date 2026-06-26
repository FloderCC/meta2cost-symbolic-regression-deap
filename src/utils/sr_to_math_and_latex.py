def parse_symbolic(expr: str) -> str:
    expr = expr.strip()

    # If it's just a variable or a number, return as is
    if "(" not in expr:
        return expr

    # Helper: split argument list at top-level commas
    def split_args(s: str):
        args = []
        depth = 0
        start = 0
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                args.append(s[start:i].strip())
                start = i + 1
        args.append(s[start:].strip())
        return args

    # Main recursive parser
    def _parse(e: str) -> str:
        e = e.strip()
        # Bare atom (variable or number)
        if "(" not in e:
            return e

        # Function name is before first "("
        idx = e.find("(")
        fname = e[:idx].strip()
        inner = e[idx + 1:-1].strip()  # strip outer parentheses

        # Split arguments at top-level commas
        arg_strs = split_args(inner)
        args = [_parse(a) for a in arg_strs]

        # Map to infix / standard form
        if fname == "add" and len(args) == 2:
            return f"({args[0]} + {args[1]})"
        elif fname == "sub" and len(args) == 2:
            return f"({args[0]} - {args[1]})"
        elif fname == "mul" and len(args) == 2:
            return f"({args[0]} * {args[1]})"
        elif fname == "div" and len(args) == 2:
            return f"({args[0]} / {args[1]})"
        elif fname == "pow" and len(args) == 2:
            return f"({args[0]}**{args[1]})"
        elif fname == "sq2" and len(args) == 1:
            return f"({args[0]}**2)"
        elif fname == "sqrt" and len(args) == 1:
            return f"sqrt({args[0]})"
        elif fname == "exp" and len(args) == 1:
            return f"exp({args[0]})"
        elif fname == "log" and len(args) == 1:
            return f"log({args[0]})"
        elif fname == "identity" and len(args) == 1:
            return args[0]
        elif fname == "sq3" and len(args) == 1:
            return f"({args[0]}**3)"
        else:
            # Unknown function: keep functional form but with parsed args
            return f"{fname}(" + ", ".join(args) + ")"

    # Optional: remove redundant outer parentheses
    def strip_outer_parens(s: str) -> str:
        s = s.strip()
        if not (s.startswith("(") and s.endswith(")")):
            return s
        depth = 0
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth == 0 and i != len(s) - 1:
                return s  # outer parens are not redundant
        return s[1:-1].strip()

    return strip_outer_parens(_parse(expr))


def symbolic_to_latex(expr: str, round_digits: int | None = 2) -> str:
    expr = expr.strip()

    def format_atom(e: str) -> str:
        """
        Format variables/numbers without simplifying the expression.
        If e is numeric, optionally round it.
        """
        e = e.strip()

        try:
            value = float(e)

            if round_digits is None:
                return e

            rounded = round(value, round_digits)

            # Avoid showing -0.00
            if rounded == 0:
                rounded = 0.0

            # Use fixed decimal places, e.g., 13.70
            return f"{rounded:.{round_digits}f}"

        except ValueError:
            # Variable or unknown atom
            return e

    def split_args(s: str):
        args = []
        depth = 0
        start = 0

        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                args.append(s[start:i].strip())
                start = i + 1

        last = s[start:].strip()
        if last:
            args.append(last)

        return args

    def _latex(e: str) -> str:
        e = e.strip()

        # Atom: variable or number
        if "(" not in e:
            return format_atom(e)

        if not e.endswith(")"):
            return format_atom(e)

        idx = e.find("(")
        fname = e[:idx].strip()
        inner = e[idx + 1:-1].strip()

        arg_strs = split_args(inner)
        args = [_latex(a) for a in arg_strs]

        if fname == "add" and len(args) == 2:
            return rf"\left({args[0]} + {args[1]}\right)"

        elif fname == "sub" and len(args) == 2:
            return rf"\left({args[0]} - {args[1]}\right)"

        elif fname == "mul" and len(args) == 2:
            return rf"\left({args[0]} \times {args[1]}\right)"

        elif fname == "div" and len(args) == 2:
            return rf"\frac{{{args[0]}}}{{{args[1]}}}"

        elif fname == "pow" and len(args) == 2:
            return rf"\left({args[0]}\right)^{{{args[1]}}}"

        elif fname == "sq2" and len(args) == 1:
            return rf"\left({args[0]}\right)^2"

        elif fname == "sq3" and len(args) == 1:
            return rf"\left({args[0]}\right)^3"

        elif fname == "sqrt" and len(args) == 1:
            return rf"\sqrt{{{args[0]}}}"

        elif fname == "exp" and len(args) == 1:
            return rf"\exp\left({args[0]}\right)"

        elif fname == "log" and len(args) == 1:
            return rf"\log\left({args[0]}\right)"

        elif fname == "identity" and len(args) == 1:
            return args[0]

        else:
            return rf"\operatorname{{{fname}}}\left(" + ", ".join(args) + r"\right)"

    return _latex(expr)


import multiprocessing as mp


def _sympy_locals():
    import sympy as sp

    symbols = {f"X{i}": sp.Symbol(f"X{i}") for i in range(100)}
    functions = {
        "sqrt": sp.sqrt,
        "exp": sp.exp,
        "log": sp.log,
    }
    return {**symbols, **functions}


def _round_sympy_floats(expr, round_digits: int | None):
    if round_digits is None:
        return expr

    import sympy as sp

    return expr.xreplace({
        n: sp.Float(n, round_digits)
        for n in expr.atoms(sp.Float)
    })


def _simplify_worker(infix_expr: str, round_digits: int | None, queue) -> None:
    import sympy as sp

    parsed = sp.sympify(infix_expr, locals=_sympy_locals())
    simplified = sp.simplify(parsed)
    simplified = _round_sympy_floats(simplified, round_digits)
    queue.put(str(simplified))


def _full_simplify_with_timeout(
    infix_expr: str,
    round_digits: int | None,
    timeout_seconds: float,
) -> str | None:
    ctx = mp.get_context("spawn")
    queue = ctx.Queue(maxsize=1)
    process = ctx.Process(
        target=_simplify_worker,
        args=(infix_expr, round_digits, queue),
    )

    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join()
        return None

    if process.exitcode != 0 or queue.empty():
        return None

    return queue.get()


def simplify_infix_expr(
    infix_expr: str,
    round_digits: int | None = 3,
    *,
    full_simplify: bool = False,
    timeout_seconds: float = 60.0,
) -> str:
    """
    Convert an infix expression through SymPy and optionally try full simplify.

    SymPy's full simplify can take hours on large symbolic-regression trees, so
    it is opt-in and time-bounded. The default path only parses and rounds
    floats, which keeps this function predictable for large expressions.
    """
    import sympy as sp

    parsed = sp.sympify(infix_expr, locals=_sympy_locals())

    if full_simplify:
        try:
            simplified = _full_simplify_with_timeout(
                infix_expr,
                round_digits,
                timeout_seconds,
            )
        except (RuntimeError, OSError):
            simplified = None

        if simplified is not None:
            return simplified

    parsed = _round_sympy_floats(parsed, round_digits)
    return str(parsed)


# ================= EXAMPLE USAGE =================

# Best Huber loss: 0.011562, Train R^2: 0.7266, Test R^2: 0.7132, Size: 400 nodes, Height: 30
symbolic_expr_1 = """
log(sqrt(log(add(add(add(add(mul(div(X8, X11), sqrt(div(mul(X14, mul(sqrt(identity(sqrt(mul(div(49.89372797736567, X8), sqrt(div(X0, sq2(add(sqrt(mul(sq2(sub(add(mul(X17, sq2(sq2(sq3(sub(X2, X6))))), mul(X16, X2)), sq2(X18))), X3)), sq3(sub(X11, X12)))))))))), mul(X1, mul(X14, 26.074596876040758)))), exp(sqrt(X3))))), sqrt(13.703715308235843)), div(mul(log(X8), sqrt(mul(X14, mul(sqrt(identity(sqrt(mul(div(X8, sqrt(mul(X0, sq2(add(mul(sub(sq3(X18), X16), X2), sq3(sub(X10, X1))))))), sqrt(div(X11, sq2(add(sqrt(mul(sqrt(mul(sq2(sub(add(sub(X18, X15), mul(X17, X8)), exp(-19.93995913916946))), X2)), sqrt(X8))), sqrt(div(X13, identity(add(sq3(sq3(X15)), mul(X5, sq3(sq3(X7))))))))))))))), div(mul(mul(X12, 13.703715308235843), sqrt(mul(add(add(div(div(X11, sq2(add(sqrt(sq3(sqrt(X6))), sq3(sub(X7, X0))))), sq2(add(sqrt(mul(sqrt(log(X1)), X4)), sq3(sub(X7, X0))))), sub(mul(X14, 9.218220194591623), X6)), div(mul(log(sq2(X2)), div(X8, sqrt(mul(X0, sq2(add(sqrt(X2), sq3(sub(X15, X11)))))))), X11)), mul(X14, 13.703715308235843)))), X1))))), X1)), mul(div(div(X8, sq2(add(X2, sq3(sub(sqrt(div(X11, sq2(add(X10, sqrt(div(X17, identity(add(sq3(div(sq2(X4), X8)), mul(X15, X8))))))))), X0))))), X11), sqrt(div(49.89372797736567, sq2(X3))))), mul(div(mul(log(add(add(div(mul(log(X8), sqrt(mul(X18, mul(sqrt(identity(sqrt(mul(div(X8, sqrt(mul(mul(X2, 23.345614094236737), 23.345614094236737))), sqrt(div(X18, sq2(add(sqrt(mul(X2, exp(exp(X0)))), sq3(X10))))))))), 14.185678860088018)))), X1), div(mul(sqrt(mul(sq2(sub(add(sq2(div(X8, sq2(add(div(22.0684821564206, sq2(X2)), sq3(sub(X6, X5)))))), sub(4.903677894316246, X2)), sq2(X4))), X4)), X4), add(add(exp(sq2(sq3(X15))), mul(mul(X11, mul(sqrt(identity(sqrt(mul(X5, sqrt(div(mul(sq3(X2), X12), sq2(add(sqrt(mul(X4, sq2(add(exp(X5), 37.79477104448958)))), sq3(sub(X10, X11)))))))))), add(14.185678860088018, X11))), mul(identity(sqrt(div(X5, sq2(add(X0, mul(X3, div(X2, sqrt(mul(X1, mul(X1, sq2(add(X9, sq3(sub(X11, X5)))))))))))))), sub(X1, 3.6758582222464895)))), div(49.89372797736567, sq2(add(X5, sqrt(mul(div(X8, X11), sqrt(div(X0, X2)))))))))), div(X8, sq2(add(div(sq2(X5), -2.072713359770596), sq3(sub(X2, X5))))))), sqrt(mul(sqrt(mul(add(X9, X12), X4)), mul(X18, sqrt(X3))))), X11), sqrt(mul(X13, 49.89372797736567)))))))
"""

# Best Huber loss: 0.011081, Train R^2: 0.7380, Test R^2: 0.7198, Size: 400 nodes, Height: 29
symbolic_expr_2 = """
div(33.5638701915741, add(X7, add(div(X6, add(X14, mul(X4, mul(X18, mul(add(sub(sqrt(exp(exp(X15))), X6), X13), log(4.443030977881925)))))), add(sqrt(div(X11, X3)), add(div(X11, add(X4, mul(mul(exp(X9), add(-20.653032127428073, mul(mul(X4, exp(sqrt(X3))), div(sq3(exp(identity(div(X5, identity(0.2931779161181822))))), sub(sq2(X2), 0.3120032833018058))))), div(identity(div(16.527167914853564, X3)), X8)))), add(div(X11, add(add(mul(X18, log(X3)), add(X13, X14)), add(X13, X14))), add(div(X1, add(X12, X10)), add(add(div(X11, add(X6, div(add(div(X1, X10), mul(mul(mul(X18, add(X16, mul(mul(sq3(X18), exp(sqrt(X3))), div(0.6167516132111217, exp(exp(X18)))))), div(X2, sq3(sqrt(X1)))), div(sq3(X18), X1))), X13))), mul(sqrt(sqrt(sqrt(div(sqrt(X2), div(div(sqrt(X3), add(div(add(sq3(sq2(X0)), sq3(sqrt(sq3(sq3(log(X1)))))), add(0.2931779161181822, sq3(sq3(sq3(sq3(div(sq2(mul(div(X4, X2), exp(X18))), sq2(X11)))))))), X17)), add(add(sq2(X16), mul(mul(sq3(mul(X0, X1)), X17), sq2(sq3(log(X2))))), X16)))))), X15)), add(sqrt(div(X9, X11)), add(div(add(add(div(X11, add(exp(identity(div(X5, add(mul(sub(X6, 3.922823513181264), exp(X15)), X1)))), div(X1, X8))), mul(48.251286620685036, X15)), X10), add(X4, mul(49.92924580592823, div(X3, X2)))), add(div(3.922823513181264, sub(exp(X6), X5)), add(div(X1, add(sq3(exp(identity(div(X5, add(add(div(X11, add(exp(identity(div(X11, sub(X4, 37.97287145620216)))), X7)), mul(X9, X15)), X18))))), mul(1.7488105760395811, div(X3, add(sq3(exp(sq3(X0))), exp(X5)))))), add(div(X1, add(sq3(exp(identity(div(sqrt(X10), sqrt(X3))))), mul(sq3(exp(sq3(X0))), X18))), add(X7, add(div(X1, add(add(X5, X14), mul(mul(0.9773512415938796, add(X11, mul(mul(X12, exp(X12)), div(X12, sq2(X11))))), div(X11, X8)))), add(div(X4, -31.513873970639562), add(div(X11, add(X10, div(add(div(X2, X10), mul(mul(33.5638701915741, add(X2, exp(X12))), div(12.032890547823584, X8))), add(div(mul(sq2(X10), X14), div(37.97287145620216, exp(sq3(X18)))), sq3(X6))))), add(div(add(33.5638701915741, 43.55355368057943), add(X4, div(add(div(-9.22508859226695, X10), mul(mul(X6, add(exp(exp(X0)), mul(mul(log(X2), exp(sqrt(X3))), div(X2, X8)))), div(add(X2, -9.22508859226695), X8))), sub(X3, X13)))), add(div(add(-39.368376250880644, sub(X9, X4)), add(X4, mul(X17, div(identity(sq2(sub(X11, X5))), X0)))), 33.33746993153734)))))))))))))))))))
"""

# Best Huber loss: 0.011905, Train R^2: 0.7185, Test R^2: 0.6878, Size: 400 nodes, Height: 29
symbolic_expr_3 = """
NP
"""


def main() -> None:
    symbolic_expr = symbolic_expr_1

    infix_expr = parse_symbolic(symbolic_expr)
    print("Infix expression:")
    print(infix_expr)

    print("\nLaTeX expression:")
    latex_expr = symbolic_to_latex(symbolic_expr)
    print(latex_expr)

    short_expr = simplify_infix_expr(infix_expr)

    print("\nSimplified infix expression:")
    print(short_expr)

    print("\nSimplified infix expression in Latex:")
    print(symbolic_to_latex(short_expr))


if __name__ == "__main__":
    main()
