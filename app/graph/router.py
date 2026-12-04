import re


class QueryRouter:
    """Route greetings, document questions, database questions, or hybrid queries."""

    GREETING_PATTERNS = (
        r"hi",
        r"hello",
        r"hey",
        r"hi there",
        r"hello there",
        r"good morning",
        r"good afternoon",
        r"good evening",
        r"how are you",
        r"thanks",
        r"thank you",
        r"bye",
        r"goodbye",
    )

    HYBRID_KEYWORDS = (
        "and how many",
        "and how much",
        "combine",
        "document and database",
        "document and sql",
        "compare the policy",
        "compare the policies",
    )

    RAG_KEYWORDS = (
        "resume",
        "resumes",
        "cv",
        "curriculum vitae",
        "uploaded file",
        "uploaded files",
        "uploaded document",
        "uploaded documents",
        "document",
        "documents",
        "pdf",
        "pdfs",
        "project manager",
        "project managers",
        "project location",
        "project locations",
        "project status",
        "project statuses",
        "target completion date",
        "target completion dates",
        "current risk",
        "current risks",
        "policy",
        "policies",
        "guideline",
        "guidelines",
        "manual",
        "manuals",
        "contract",
        "contracts",
        "report",
        "reports",
        "according to the file",
        "according to the files",
        "according to the document",
        "according to the documents",
        "summarize",
        "summarise",
        "explain the document",
        "what is in the file",
        "what is in the files",
        "what is in the document",
        "what is in the documents",
        "what is in the resume",
        "what is in the resumes",
        "what does the file say",
        "what do the files say",
        "what does the document say",
        "what do the documents say",
    )

    SQL_KEYWORDS = (
        "customer",
        "customers",
        "order",
        "orders",
        "database",
        "database records",
        "total sales",
        "revenue",
        "count",
        "average",
        "maximum",
        "minimum",
        "highest",
        "lowest",
        "greater than",
        "less than",
        "above",
        "below",
        "how many",
        "how much",
        "show me",
        "list all",
    )

    # Words that clearly ask for database work. A question that also has
    # document intent is treated as hybrid.
    SQL_STRONG_KEYWORDS = (
        "database",
        "database records",
        "total sales",
        "revenue",
        "count",
        "average",
        "maximum",
        "minimum",
        "highest",
        "lowest",
        "how many",
        "how much",
    )

    # Numeric comparison phrases indicate hybrid only when paired with a
    # database domain noun (so "service credit below 99.95%" stays RAG).
    SQL_COMPARATOR_KEYWORDS = (
        "greater than",
        "less than",
        "above",
        "below",
    )
    SQL_ENTITY_KEYWORDS = (
        "customer",
        "customers",
        "order",
        "orders",
        "database",
        "database records",
        "revenue",
        "total sales",
    )

    # Everything else in SQL_KEYWORDS ("customers", "orders", "show me", ...)
    # is a weak signal: those words also appear in ordinary document
    # questions such as "refund policy for enterprise customers".

    @classmethod
    def _contains_phrase(cls, question: str, phrases: tuple[str, ...]) -> bool:
        """Match phrases without accidentally matching inside other words."""
        return any(
            re.search(
                rf"(?<!\w){re.escape(phrase)}(?!\w)",
                question,
            )
            is not None
            for phrase in phrases
        )

    def route(self, question: str) -> str:
        """Return general, rag, sql, or hybrid."""
        normalized = " ".join(question.casefold().split()).strip()

        if not normalized:
            return "general"

        # Greetings and conversational messages should never query the database.
        if normalized.strip(" \t!.,?") in self.GREETING_PATTERNS:
            return "general"

        # Cross-source questions must take priority over single-source routing.
        if self._contains_phrase(normalized, self.HYBRID_KEYWORDS):
            return "hybrid"

        has_rag_intent = self._contains_phrase(normalized, self.RAG_KEYWORDS)
        has_sql_intent = self._contains_phrase(normalized, self.SQL_KEYWORDS)
        has_strong_sql_intent = self._contains_phrase(
            normalized, self.SQL_STRONG_KEYWORDS
        ) or (
            self._contains_phrase(normalized, self.SQL_COMPARATOR_KEYWORDS)
            and self._contains_phrase(normalized, self.SQL_ENTITY_KEYWORDS)
        )

        # Document intent plus a clear request for database work is hybrid.
        if has_rag_intent and has_strong_sql_intent:
            return "hybrid"

        # Document intent wins over incidental database nouns such as
        # "customers" or "orders" ("refund policy for enterprise customers").

        if has_rag_intent:
            return "rag"

        if has_sql_intent:
            return "sql"

        # Do not guess that an unrecognized question is a database query.
        return "general"

