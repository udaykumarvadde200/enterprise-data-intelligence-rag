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
        "api",
        "rate limit",
        "rate limits",
        "rate limiting",
        "requests per minute",
        "upload",
        "upload limit",
        "payload limit",
        "retry-after",
        "backoff",
        "procurement",
        "vendor",
        "approval",
        "rpo",
        "rto",
        "disaster recovery",
        "ingestion",
        "concurrent ingestion",
        "ingestion worker",
        "ingestion workers",
        "health probe",
        "specification",
        "quota",
        "quotas",
        "sla",
        "uptime",
        "endpoint",
        "endpoints",
        # HR, leave, remote work, onboarding, procurement
        "vacation",
        "vacation days",
        "leave",
        "paid leave",
        "roll over",
        "carry forward",
        "remote work",
        "remote hire",
        "remote hires",
        "home desk",
        "workstation",
        "stipend",
        "allowance",
        "reimbursement",
        "expense",
        "expenses",
        "onboarding",
        "procurement",
        # Security, compliance, retention, operations
        "rule",
        "rules",
        "encryption",
        "retention",
        "compliance",
        "two-factor",
        "2fa",
        "mfa",
        "authenticator",
        "bypass token",
        "lockout",
        "privilege escalation",
        "alert code",
        "diagnostic code",
        "incident",
        "escalation",
        "disaster recovery",
        "deployment gate",
        "canary",
        "rollback",
        "service tier",
        "invoice credit",
        "service credit",
        "cutover",
        # System & database protection specification terms
        "protections",
        "long-running",
        "statement timeout",
        "query timeout",
        "sql queries",
        "result cap",
        "row cap",
    )

    RAG_PATTERNS = (
        re.compile(r"\bhttp\s+\d{3}\b", re.IGNORECASE),
        re.compile(
            r"\b(?:err|pol|sla|sku|gate|ret|inc|iam|hr)-[a-z0-9-]+\b",
            re.IGNORECASE,
        ),
        re.compile(r"/(?:ask|health|ready|documents(?:/upload)?)\b", re.IGNORECASE),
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

    # Unambiguous database-only signals.
    SQL_STRONG_KEYWORDS = (
        "database",
        "database records",
        "total sales",
        "revenue",
    )

    # Generic quantifiers and comparators indicate hybrid (or strong SQL intent)
    # only when paired with a database domain noun.
    SQL_QUANTIFIER_KEYWORDS = (
        "count",
        "average",
        "maximum",
        "minimum",
        "highest",
        "lowest",
        "how many",
        "how much",
    )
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
    SYSTEM_SPEC_PHRASES = (
        "protections",
        "long-running",
        "statement timeout",
        "query timeout",
        "sql queries",
        "result cap",
        "row cap",
    )
    DATA_ENTITY_KEYWORDS = (
        "customer",
        "customers",
        "order",
        "orders",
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

        has_rag_intent = self._contains_phrase(
            normalized, self.RAG_KEYWORDS
        ) or any(pattern.search(normalized) is not None for pattern in self.RAG_PATTERNS)
        has_sql_intent = self._contains_phrase(normalized, self.SQL_ENTITY_KEYWORDS)
        has_strong_sql_intent = self._contains_phrase(
            normalized, self.SQL_STRONG_KEYWORDS
        ) or (
            (
                self._contains_phrase(normalized, self.SQL_COMPARATOR_KEYWORDS)
                or self._contains_phrase(normalized, self.SQL_QUANTIFIER_KEYWORDS)
            )
            and self._contains_phrase(normalized, self.SQL_ENTITY_KEYWORDS)
        )

        is_system_spec = self._contains_phrase(
            normalized, self.SYSTEM_SPEC_PHRASES
        ) and not self._contains_phrase(normalized, self.DATA_ENTITY_KEYWORDS)

        # Document intent plus a clear request for database work is hybrid.
        if has_rag_intent and has_strong_sql_intent and not is_system_spec:
            return "hybrid"

        # Document intent wins over incidental database nouns such as
        # "customers" or "orders" ("refund policy for enterprise customers").

        if has_rag_intent:
            return "rag"

        if has_sql_intent:
            return "sql"

        # Do not guess that an unrecognized question is a database query.
        return "general"

