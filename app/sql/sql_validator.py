from collections.abc import Iterable
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import traverse_scope

from app.db.schema import (
    DEFAULT_ALLOWED_SQL_TABLES,
    DISALLOWED_SQL_SCHEMAS,
)


class SQLValidator:
    # Statement types that must never appear anywhere in an accepted query,
    # including inside CTEs and subqueries (e.g. WITH d AS (DELETE ...)).
    _WRITE_NODE_NAMES = (
        "Insert",
        "Update",
        "Delete",
        "Merge",
        "Create",
        "Drop",
        "Alter",
        "Command",
        "Copy",
        "TruncateTable",
        "Set",
        "Analyze",
    )
    WRITE_NODES = tuple(
        getattr(exp, name)
        for name in _WRITE_NODE_NAMES
        if hasattr(exp, name)
    )

    # Non-anonymous AST functions that expose DB metadata or amplify CPU/rows.
    _DISALLOWED_FUNCTION_NAMES = (
        "CurrentVersion",
        "CurrentUser",
        "SessionUser",
        "CurrentDatabase",
        "CurrentSchema",
        "ExplodingGenerateSeries",
        "XMLTable",
    )
    DISALLOWED_FUNCTION_NODES = tuple(
        getattr(exp, name)
        for name in _DISALLOWED_FUNCTION_NAMES
        if hasattr(exp, name)
    )

    # sqlglot parses functions it does not model as exp.Anonymous. Those are
    # rejected unless allowlisted. This blocks pg_sleep, pg_read_file,
    # nextval, lo_import, dblink, set_config and similar side-effecting or
    # file/network-reaching functions.
    ALLOWED_ANONYMOUS_FUNCTIONS = frozenset({"age"})

    DISALLOWED_SYSTEM_SCHEMAS = DISALLOWED_SQL_SCHEMAS

    def __init__(
        self,
        allowed_tables: Iterable[str] | None = None,
        allowed_schemas: Iterable[str] | None = None,
    ) -> None:
        tables = (
            DEFAULT_ALLOWED_SQL_TABLES
            if allowed_tables is None
            else frozenset(
                str(name).strip() for name in allowed_tables if str(name).strip()
            )
        )
        if not tables:
            raise ValueError("allowed_tables must not be empty.")
        self.allowed_tables = tables

        if allowed_schemas is None:
            self.allowed_schemas = None
        else:
            schemas = frozenset(
                str(name).strip().lower()
                for name in allowed_schemas
                if str(name).strip()
            )
            if not schemas:
                raise ValueError("allowed_schemas must not be empty.")
            self.allowed_schemas = schemas

    def validate_syntax(self, sql: str) -> bool:
        try:
            sqlglot.parse_one(sql, dialect="postgres")
            return True
        except SqlglotError:
            # ParseError and TokenError (e.g. prose containing an
            # apostrophe) must both be reported as invalid SQL.
            return False

    @staticmethod
    def _pg_identifier(node) -> str | None:
        """Apply PostgreSQL identifier folding: unquoted -> lower, quoted -> exact."""
        if node is None:
            return None
        if isinstance(node, exp.Identifier):
            return node.this if node.quoted else node.this.lower()
        if isinstance(node, exp.Star):
            return "*"
        return str(node).lower()

    @classmethod
    def _is_disallowed_schema(cls, schema_name: str) -> bool:
        folded = schema_name.lower()
        return folded in cls.DISALLOWED_SYSTEM_SCHEMAS or folded.startswith(
            "pg_temp"
        )

    def _allowed_schemas(self, schema: dict) -> set[str]:
        if "schemas" in schema and schema["schemas"]:
            configured = {str(name).lower() for name in schema["schemas"]}
        elif schema.get("schema"):
            configured = {str(schema["schema"]).lower()}
        else:
            configured = {"public"}

        allowed = {
            name
            for name in configured
            if not self._is_disallowed_schema(name)
        }
        if self.allowed_schemas is not None:
            allowed &= self.allowed_schemas
        return allowed

    @classmethod
    def _cte_lookup(cls, scope: Any) -> dict[str, Any]:
        ctes: dict[str, Any] = {}
        for raw_key, cte_scope in (
            getattr(scope, "cte_sources", None) or {}
        ).items():
            parent = getattr(cte_scope.expression, "parent", None)
            alias_expr = (
                parent.args.get("alias")
                if isinstance(parent, exp.CTE)
                else None
            )
            if alias_expr is not None and isinstance(
                alias_expr.this, exp.Identifier
            ):
                cte_name = cls._pg_identifier(alias_expr.this)
            else:
                cte_name = raw_key.lower()
            if cte_name:
                ctes[cte_name] = cte_scope
        return ctes

    @classmethod
    def _scope_output_columns(
        cls,
        sub_scope: Any,
        valid_schema: dict[str, set[str]],
        allowed_schemas: set[str],
        visited: set[int] | None = None,
    ) -> set[str]:
        visited = set(visited or set())
        scope_id = id(sub_scope)
        if scope_id in visited:
            return set()
        visited.add(scope_id)

        parent = getattr(sub_scope.expression, "parent", None)
        if isinstance(parent, exp.CTE):
            alias_expr = parent.args.get("alias")
            cte_cols = (
                alias_expr.args.get("columns")
                if alias_expr is not None
                else None
            )
            if cte_cols:
                return {
                    name
                    for col in cte_cols
                    if (name := cls._pg_identifier(col)) is not None
                }

        outputs: set[str] = set()
        for item in sub_scope.expression.selects:
            if isinstance(item, exp.Star) or (
                isinstance(item, exp.Column)
                and (isinstance(item.this, exp.Star) or item.name == "*")
            ):
                sub_sources = cls._resolve_scope_sources(
                    sub_scope, valid_schema, allowed_schemas
                )
                if sub_sources is not None:
                    for src in sub_sources.values():
                        if isinstance(src, exp.Table):
                            tname = cls._pg_identifier(src.this)
                            if tname:
                                outputs.update(valid_schema.get(tname, set()))
                        elif isinstance(src, type(sub_scope)):
                            outputs.update(
                                cls._scope_output_columns(
                                    src, valid_schema, allowed_schemas, visited
                                )
                            )
                continue

            if isinstance(item, exp.Alias):
                alias_node = item.args.get("alias")
                name = cls._pg_identifier(alias_node)
            elif isinstance(item, exp.Column):
                name = cls._pg_identifier(item.this)
            else:
                name = cls._pg_identifier(item.alias_or_name)

            if name:
                outputs.add(name)

        return outputs

    @classmethod
    def _selected_source_key(cls, raw_key: str, node: Any) -> str:
        alias_expr = node.args.get("alias") if hasattr(node, "args") else None
        if alias_expr is None:
            parent = getattr(node, "parent", None)
            if isinstance(parent, exp.Subquery):
                alias_expr = parent.args.get("alias")

        if alias_expr is not None and isinstance(
            alias_expr.this, exp.Identifier
        ):
            return cls._pg_identifier(alias_expr.this) or raw_key.lower()

        if isinstance(node, exp.Table):
            return cls._pg_identifier(node.this) or raw_key.lower()

        return raw_key.lower()

    @classmethod
    def _resolve_scope_sources(
        cls,
        scope: Any,
        valid_schema: dict[str, set[str]],
        allowed_schemas: set[str],
    ) -> dict[str, Any] | None:
        ctes = cls._cte_lookup(scope)
        resolved: dict[str, Any] = {}

        selected = getattr(scope, "selected_sources", None)
        entries = (
            selected.items()
            if selected is not None
            else ((k, (v, v)) for k, v in scope.sources.items())
        )

        for raw_key, (node, source) in entries:
            key = cls._selected_source_key(raw_key, node)
            if isinstance(source, exp.Table):
                table_name = cls._pg_identifier(source.this)
                if (
                    source.args.get("db") is None
                    and source.args.get("catalog") is None
                    and table_name in ctes
                ):
                    resolved[key] = ctes[table_name]
                    continue

                if source.args.get("catalog") is not None:
                    return None

                schema_name = cls._pg_identifier(source.args.get("db"))
                if schema_name is not None and (
                    cls._is_disallowed_schema(schema_name)
                    or schema_name not in allowed_schemas
                ):
                    return None

                if table_name not in valid_schema:
                    return None

                resolved[key] = source
            else:
                resolved[key] = source

        return resolved

    def validate_schema(self, sql: str, schema: dict) -> bool:
        try:
            parsed_sql = sqlglot.parse_one(sql, dialect="postgres")
            scopes = traverse_scope(parsed_sql)
        except SqlglotError:
            return False

        valid_schema: dict[str, set[str]] = {}
        effective_allowed = set(self.allowed_tables)
        if schema.get("allowed_tables") is not None:
            effective_allowed &= {
                str(table).strip()
                for table in schema["allowed_tables"]
                if str(table).strip()
            }

        for table_name in schema.get("tables", []):
            table_str = str(table_name)
            if table_str in effective_allowed:
                valid_schema.setdefault(table_str, set())

        for (
            table_name,
            column_name,
            _data_type,
            _is_nullable,
            _default,
            _position,
        ) in schema["columns"]:
            table_str = str(table_name)
            if table_str in effective_allowed:
                valid_schema.setdefault(table_str, set()).add(str(column_name))

        allowed_schemas = self._allowed_schemas(schema)

        for scope in scopes:
            sources = self._resolve_scope_sources(
                scope, valid_schema, allowed_schemas
            )
            if sources is None:
                return False

            select_aliases = {
                alias_name
                for item in getattr(scope.expression, "selects", [])
                if isinstance(item, exp.Alias)
                and (alias_name := self._pg_identifier(item.args.get("alias")))
            }

            # Validate only columns belonging to this SELECT,
            # excluding columns inside nested SELECT expressions.
            for column in (
                column
                for column in scope.expression.find_all(exp.Column)
                if column.find_ancestor(exp.Select) is scope.expression
            ):
                if column.args.get("catalog") is not None:
                    return False

                col_schema = self._pg_identifier(column.args.get("db"))
                if col_schema is not None and col_schema not in allowed_schemas:
                    return False

                table_reference = self._pg_identifier(column.args.get("table"))

                if isinstance(column.this, exp.Star) or column.name == "*":
                    if (
                        table_reference is not None
                        and table_reference not in sources
                    ):
                        return False
                    continue

                column_name = self._pg_identifier(column.this)
                if not column_name:
                    return False

                if table_reference is not None:
                    source = sources.get(table_reference)

                    if source is None:
                        return False

                    if isinstance(source, exp.Table):
                        table_name = self._pg_identifier(source.this)
                        if column_name not in valid_schema.get(
                            table_name, set()
                        ):
                            return False

                    elif isinstance(source, type(scope)):
                        # CTE or derived-table source.
                        output_columns = self._scope_output_columns(
                            source, valid_schema, allowed_schemas
                        )
                        if column_name not in output_columns:
                            return False
                    else:
                        return False

                else:
                    if (
                        column_name in select_aliases
                        and column.find_ancestor(exp.Order) is not None
                    ):
                        continue

                    matching_sources = []

                    for source in sources.values():
                        if isinstance(source, exp.Table):
                            table_name = self._pg_identifier(source.this)
                            if column_name in valid_schema.get(
                                table_name, set()
                            ):
                                matching_sources.append(table_name)

                        elif isinstance(source, type(scope)):
                            output_columns = self._scope_output_columns(
                                source, valid_schema, allowed_schemas
                            )
                            if column_name in output_columns:
                                matching_sources.append(source)

                    # Reject missing or ambiguous unqualified columns.
                    if len(matching_sources) != 1:
                        return False

        return True

    def validate_read_only(self, sql: str) -> bool:
        try:
            statements = sqlglot.parse(sql, dialect="postgres")
        except SqlglotError:
            return False

        # Require exactly one non-empty SQL statement.
        if len(statements) != 1:
            return False

        parsed_sql = statements[0]

        # Only ordinary SELECT queries are allowed.
        if not isinstance(parsed_sql, exp.Select):
            return False

        # SELECT INTO creates a table; reject it.
        if parsed_sql.args.get("into") is not None:
            return False

        # Reject row-locking clauses such as FOR UPDATE.
        if parsed_sql.args.get("locks"):
            return False

        # Reject data-modifying statements nested anywhere in the query.
        if self.WRITE_NODES and parsed_sql.find(*self.WRITE_NODES):
            return False

        # Reject built-in functions that expose metadata or amplify rows/CPU.
        if (
            self.DISALLOWED_FUNCTION_NODES
            and parsed_sql.find(*self.DISALLOWED_FUNCTION_NODES)
        ):
            return False

        # Reject functions sqlglot does not recognize, unless allowlisted.
        for function in parsed_sql.find_all(exp.Anonymous):
            if function.name.lower() not in self.ALLOWED_ANONYMOUS_FUNCTIONS:
                return False

        return True