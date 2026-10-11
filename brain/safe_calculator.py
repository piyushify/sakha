import ast
import operator

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

def evaluate(node):
    if isinstance(node, ast.Expression):
        return evaluate(node.body)
    
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("Booleans are not allowed.")
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed.")
        
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left = evaluate(node.left)
        right = evaluate(node.right)

        if isinstance(node, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent is too large.")

        result = BINARY[type(node.op)] (left, right)

        if isinstance(result, (int, float)) and abs(result) > 1e100:
            raise ValueError("Result is too large.")

        return result

    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](evaluate(node.operand))

    raise ValueError("That expression is not allowed.")

def calculate(expression):
    if len(expression) > 100:
        raise ValueError("Expression is too long.")

    tree =  ast.parse(expression, mode="eval")
    result = evaluate(tree)

    if not isinstance(result, (int, float)) or not __import__(
        "math"
    ).isfinite(result):
        raise ValueError("Result is not a finite number.")
    return result