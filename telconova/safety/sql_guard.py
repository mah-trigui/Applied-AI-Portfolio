"""AST-based SQL guard: one read-only SELECT over allow-listed tables."""
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

_FORBIDDEN_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                    exp.Command, exp.Copy, exp.Pragma, exp.Set, exp.Merge, exp.TruncateTable,
                    exp.Attach, exp.Detach, exp.Grant)
_FORBIDDEN_FUNCTIONS = ("read_", "glob", "getenv", "scan_", "_scan", "query", "which_secret",
                        "duckdb_", "pragma_", "sniff_csv", "load_extension")


class SQLRejected(ValueError):
    pass


def validate_sql(sql: str, allowed_tables: set[str], max_rows: int = 500) -> str:
    """Return a normalised safe query, or raise SQLRejected with the reason."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except SqlglotError as exc:
        raise SQLRejected(f"unparseable SQL: {str(exc)[:120]}") from exc
    if len(statements) != 1:
        raise SQLRejected("exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise SQLRejected("only SELECT queries are allowed")
    if tree.find(*_FORBIDDEN_NODES) or tree.find(exp.Into):
        raise SQLRejected("statement would modify state")

    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    allowed = {t.lower() for t in allowed_tables}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if table.args.get("db") or table.args.get("catalog"):
            raise SQLRejected("schema-qualified names are not allowed")
        if not isinstance(table.this, exp.Identifier):
            raise SQLRejected("table functions are not allowed")
        if name not in allowed and name not in ctes:
            raise SQLRejected(f"table not allowed: {name}")
    for func in tree.find_all(exp.Func):
        name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
        if any(name.startswith(p) or name.endswith(p) for p in _FORBIDDEN_FUNCTIONS):
            raise SQLRejected(f"function not allowed: {name}")

    if tree.args.get("limit") is None:
        tree = tree.limit(max_rows)
    return tree.sql(dialect="duckdb")
