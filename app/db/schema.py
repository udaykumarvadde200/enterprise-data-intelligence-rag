from app.db.connection import DatabaseConnection


class DatabaseSchemaInspector:
    def __init__(self, db: DatabaseConnection, schema_name: str = "public"):
        self.db = db
        self.schema_name = schema_name

    def get_tables(self):
        query = """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = %s
            ORDER BY table_name;
        """

        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (self.schema_name,))
                return [row[0] for row in cursor.fetchall()]

    def get_columns(self):
        query = """
            SELECT
                table_name,
                column_name,
                data_type,
                is_nullable,
                column_default,
                ordinal_position
            FROM information_schema.columns
            WHERE table_schema = %s
            ORDER BY table_name, ordinal_position;
        """

        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (self.schema_name,))
                return cursor.fetchall()

    def get_primary_keys(self):
        query = """
            SELECT
                tc.table_name,
                kcu.column_name
            FROM information_schema.table_constraints AS tc
            JOIN information_schema.key_column_usage AS kcu
                ON tc.constraint_name = kcu.constraint_name
                AND tc.table_schema = kcu.table_schema
                AND tc.table_name = kcu.table_name
            WHERE tc.constraint_type = 'PRIMARY KEY'
              AND tc.table_schema = %s
            ORDER BY tc.table_name, kcu.ordinal_position;
        """

        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (self.schema_name,))
                return cursor.fetchall()

    def get_foreign_keys(self):
        query = """
            SELECT
                tc.table_name,
                kcu.column_name,
                ccu.table_name AS referenced_table,
                ccu.column_name AS referenced_column
            FROM information_schema.table_constraints AS tc
            JOIN information_schema.key_column_usage AS kcu
                ON tc.constraint_name = kcu.constraint_name
                AND tc.table_schema = kcu.table_schema
                AND tc.table_name = kcu.table_name
            JOIN information_schema.constraint_column_usage AS ccu
                ON tc.constraint_name = ccu.constraint_name
                AND tc.table_schema = ccu.table_schema
            WHERE tc.constraint_type = 'FOREIGN KEY'
              AND tc.table_schema = %s
            ORDER BY tc.table_name, kcu.ordinal_position;
        """

        with self.db.connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, (self.schema_name,))
                return cursor.fetchall()

    def get_schema(self):
        """
        Return the complete database schema metadata.
        """

        return {
            "schema": self.schema_name,
            "tables": self.get_tables(),
            "columns": self.get_columns(),
            "primary_keys": self.get_primary_keys(),
            "foreign_keys": self.get_foreign_keys(),
        }