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


# ================= EXAMPLE USAGE =================

symbolic_expr_1 = """
sqrt(div(exp(div(add(div(div(sq2(X13), X2), sub(12.988635321657412, X10)), add(div(12.988635321657412, sq2(X2)), add(log(add(div(add(div(sq2(exp(sq3(sub(exp(X0), sqrt(exp(X6)))))), exp(X1)), add(mul(sq3(sq2(X1)), add(mul(mul(X3, sq3(X18)), X7), sqrt(X9))), sq2(mul(sqrt(X7), sq2(X4))))), div(X2, X11)), sq3(sq2(sq2(X13))))), X9))), 69.5722268035895)), log(add(add(add(div(X11, sqrt(add(X3, mul(mul(X5, sq3(sq3(sq3(X0)))), div(div(X2, add(sq2(sub(X5, X6)), X9)), X12))))), exp(div(div(exp(div(exp(sqrt(sqrt(X4))), 69.5722268035895)), log(add(div(div(X8, X2), sq2(sq2(sq2(sub(X6, X12))))), sqrt(exp(add(div(exp(sub(sqrt(exp(X14)), sq2(add(sq2(log(sq2(X0))), add(X13, div(X9, X1)))))), sub(X1, sqrt(X5))), add(sq3(X14), X13))))))), log(add(sq2(exp(div(X12, 74.290676027194))), add(add(div(log(sq2(X0)), add(X9, X12)), sq3(add(X13, X18))), sq2(div(sq3(X12), mul(sq3(log(div(exp(sq3(X13)), X11))), X2))))))))), exp(div(exp(mul(div(exp(X17), log(add(add(add(exp(div(add(X14, X13), mul(mul(X0, log(add(X6, sq3(sq2(sq2(div(div(X2, add(div(exp(sq2(X6)), X4), div(12.988635321657412, sq3(X18)))), 53.56315638711436))))))), X4))), exp(div(exp(div(sq2(X6), add(X4, div(log(X3), sq3(X18))))), mul(mul(X15, sq3(X0)), add(sqrt(X7), X10))))), div(add(exp(sub(X5, X11)), add(log(div(exp(X9), X3)), mul(sqrt(X7), -43.525539787537525))), 74.290676027194)), sqrt(div(sq3(exp(sqrt(X18))), mul(div(12.988635321657412, sqrt(add(X3, sq3(X6)))), mul(div(X11, sqrt(X3)), X2))))))), X15)), div(X4, X1)))), sqrt(exp(add(div(X11, X12), sub(add(div(sq2(X1), add(log(add(add(X2, exp(div(sq3(add(X1, X11)), mul(mul(sq3(X11), add(X9, X7)), log(mul(X0, X3)))))), sq3(exp(sqrt(sq2(sub(add(div(50.641811862548366, X4), X5), mul(X11, sqrt(div(sq2(X13), X2)))))))))), div(X8, exp(exp(X0))))), X0), log(add(add(sqrt(X18), sq3(sub(X0, X7))), sqrt(exp(add(div(log(add(add(exp(sq3(X14)), exp(div(sub(93.1968146134748, mul(X11, X13)), X4))), sq3(mul(X18, sq2(X11))))), add(sq2(X15), div(sqrt(div(X6, sq3(sq3(X0)))), mul(X15, exp(div(X10, X12)))))), add(div(X11, log(sq3(X12))), sub(div(X5, log(X3)), add(div(sq2(sub(X4, sq2(sq2(X15)))), mul(X0, X2)), X9))))))))))))))))
"""

symbolic_expr_2 = """
sqrt(sqrt(div(sqrt(sqrt(div(sqrt(exp(sqrt(sqrt(mul(mul(sqrt(mul(mul(div(X5, X11), div(sqrt(add(add(X8, X2), 98.38333678666703)), add(sqrt(X10), exp(X13)))), add(add(sub(div(X15, div(exp(div(X4, add(X1, X16))), X10)), X5), div(div(sq2(-50.12980327610712), X8), sqrt(X2))), sqrt(sq3(X5))))), sq3(X0)), add(mul(mul(log(sq2(sq3(X11))), add(sqrt(exp(sub(mul(X0, X6), sqrt(add(sq2(sub(mul(sqrt(sq3(sqrt(X13))), X6), X11)), mul(exp(X5), X16)))))), X9)), sqrt(X11)), add(add(sub(div(mul(sqrt(mul(mul(exp(sqrt(X18)), div(sqrt(X2), add(sq3(sq2(sq3(X15))), X3))), add(sq3(X5), sq3(X5)))), X0), X6), X5), sqrt(sq3(div(div(add(mul(sq2(-24.46086420986792), X1), 98.38333678666703), add(sq2(sq2(sub(add(X7, X13), exp(div(sqrt(sq3(X5)), sqrt(X4)))))), exp(sq3(X0)))), add(sq2(sq2(sub(X5, exp(div(sqrt(add(div(mul(X0, X11), X2), sq3(X9))), log(39.57535868108786)))))), exp(sq3(X0))))))), sqrt(sq3(X5))))))))), add(add(div(exp(div(add(log(add(div(add(div(exp(div(add(add(sqrt(X6), X9), sqrt(mul(X6, X1))), exp(mul(add(div(sqrt(sqrt(X15)), log(sqrt(X6))), add(X9, X7)), add(sqrt(div(mul(X0, sqrt(sqrt(div(X18, X6)))), sqrt(X1))), div(add(add(X9, X12), X9), div(mul(X8, X4), add(X3, 98.38333678666703)))))))), div(exp(X12), mul(X1, add(mul(sq3(X14), sqrt(add(X7, X15))), X5)))), add(div(div(exp(div(add(div(sub(X10, div(X4, X2)), sqrt(X10)), sqrt(mul(X17, mul(add(sq3(X0), sq3(X0)), X1)))), exp(add(mul(div(exp(X6), X2), X7), X13)))), div(X11, X1)), exp(sub(sq3(sqrt(sq2(sub(sub(sq3(X17), X14), sqrt(X18))))), sqrt(log(mul(div(sq3(add(X8, mul(X16, X2))), sq3(X8)), add(X2, sq3(sq3(X1))))))))), div(X5, sqrt(X2)))), exp(sq2(X14))), div(add(X13, sqrt(X5)), add(sq2(X1), sq2(sq3(div(X1, div(X4, sqrt(X13))))))))), sqrt(sqrt(sq2(sub(log(X1), sqrt(exp(sq2(exp(X7))))))))), exp(div(X5, add(X11, X11))))), exp(X13)), div(add(X9, mul(add(add(div(X1, div(mul(add(sq3(exp(X0)), sq3(sqrt(div(sqrt(exp(sqrt(sqrt(mul(mul(sqrt(mul(mul(div(X5, X11), div(sqrt(add(add(X8, X2), 98.38333678666703)), add(sqrt(X10), exp(X13)))), add(add(sub(div(X15, div(exp(div(X4, add(X1, X16))), X10)), X5), div(div(sq2(-50.12980327610712), X8), sqrt(X2))), sqrt(sq3(X5))))), sq3(X0)), add(mul(mul(log(sq2(sq3(X11))), add(sqrt(exp(sub(mul(X0, X6), sqrt(add(sq2(sub(mul(sqrt(sq3(sqrt(X13))), X6), X11)), mul(exp(sqrt(log(exp(X18)))), X16)))))), X9)), sqrt(X11)), add(add(sub(div(mul(sqrt(mul(mul(exp(sqrt(X18)), div(sqrt(X2), add(sq3(sq2(sq3(X15))), X3))), add(sq3(X5), sq3(X5)))), X0), X6), X5), sqrt(sq3(div(div(add(mul(sq2(-24.46086420986792), X1), 98.38333678666703), add(sq2(sq2(sub(add(X7, X13), exp(div(sqrt(sq3(X5)), sqrt(X4)))))), exp(sq3(X0)))), add(sq2(sq2(sub(X5, exp(div(sqrt(add(div(mul(X0, X11), X2), sq3(X9))), log(39.57535868108786)))))), exp(sq3(X0))))))), sqrt(sq3(X5))))))))), add(add(div(exp(div(add(log(add(div(add(div(exp(div(add(add(sqrt(X6), X9), sqrt(mul(X6, X1))), exp(mul(add(div(sqrt(sqrt(X15)), log(sqrt(X6))), add(X9, X7)), add(sqrt(div(mul(X0, sqrt(sqrt(div(X18, X6)))), sqrt(X1))), div(add(add(X9, X12), X9), div(mul(X8, X4), add(X3, 98.38333678666703)))))))), div(exp(X12), mul(X1, add(mul(sq3(X14), sqrt(add(X7, X15))), X5)))), add(div(div(exp(div(add(div(sub(X10, div(X4, X2)), sqrt(X10)), sqrt(mul(X17, mul(add(sq3(X0), sq3(X0)), X1)))), exp(add(mul(div(exp(X6), X2), X7), X13)))), div(X11, X1)), exp(sub(sq3(sqrt(sq2(sub(sub(sq3(X17), X14), sqrt(X18))))), sqrt(log(mul(div(sq3(add(X8, mul(X16, X2))), sq3(X8)), add(X2, sq3(sq3(X1))))))))), div(X5, sqrt(X2)))), exp(sq2(X14))), div(add(X13, sqrt(X5)), add(sq2(X1), sq2(sq3(div(X1, div(X4, sqrt(X13))))))))), sqrt(sqrt(sq2(sub(log(X1), sqrt(exp(sq2(exp(X7))))))))), exp(div(X5, add(X11, X11))))), exp(X13)), div(add(X9, mul(add(add(div(X1, div(mul(add(sq3(exp(X0)), sq3(sqrt(X3))), exp(div(X10, X6))), sq2(add(-97.92877186254793, X11)))), X5), sq3(div(sq3(X15), div(X6, log(sqrt(X2)))))), exp(sub(log(X11), sqrt(sq3(div(X4, X2))))))), X8)), sq3(div(exp(X15), exp(X1)))))))), exp(div(X10, X6))), sq2(add(-97.92877186254793, X11)))), X5), sq3(div(sq3(X15), div(X6, log(sqrt(X2)))))), exp(sub(log(X11), sqrt(sq3(div(X4, X2))))))), X8)), sq3(div(exp(X15), exp(X1))))))), X1)))
"""


symbolic_expr = symbolic_expr_1

infix_expr = parse_symbolic(symbolic_expr)
print("Infix expression:")
print(infix_expr)

print("\nSimplify LaTeX expression:")
from sympy import sympify, latex
sympy_expr = sympify(infix_expr)
latex_expr = latex(sympy_expr)
print(latex_expr)
